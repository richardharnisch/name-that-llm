// Score passages with a GGUF language model: per-token log-prob, entropy and top-1 flag.
//
// Input (written by prepare_pilot.py): a sequence of records, each
//     "<id>\t<prefix bytes>\t<passage bytes>\n" followed by the prefix and then the passage text.
// The prefix is tokenized with special tokens enabled (it holds the chat template), the passage
// without. The passage is cut to its first --max-tokens tokens. Only passage tokens are scored:
// the logits at position i give the distribution of the token at position i + 1.
//
// Output: TSV with one row per scored token:
//     id  pos  token  logprob  entropy  top1
// where pos counts passage tokens from 0, entropy is over the full vocabulary (nats) and top1 is 1
// if the token was the model's most likely token.
//
// --limit N scores only the first N records (for a quick test run).
// --repeat N scores the first N records again at the end and prints the largest difference in mean
// log-prob, as a check that the scores are deterministic.

#include "llama.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct Record {
    std::string id, prefix, passage;
};

static std::vector<Record> read_records(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        fprintf(stderr, "error: cannot open %s\n", path.c_str());
        exit(1);
    }
    std::vector<Record> out;
    std::string header;
    while (std::getline(in, header)) {
        if (header.empty()) continue;
        size_t t1 = header.find('\t'), t2 = header.find('\t', t1 + 1);
        Record r;
        r.id = header.substr(0, t1);
        size_t n_prefix = std::stoul(header.substr(t1 + 1, t2 - t1 - 1));
        size_t n_passage = std::stoul(header.substr(t2 + 1));
        r.prefix.resize(n_prefix);
        r.passage.resize(n_passage);
        in.read(r.prefix.data(), n_prefix);
        in.read(r.passage.data(), n_passage);
        if (!in) {
            fprintf(stderr, "error: input ends inside record %s\n", r.id.c_str());
            exit(1);
        }
        out.push_back(std::move(r));
    }
    return out;
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool special) {
    int n = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, false, special);
    std::vector<llama_token> tokens(n);
    if (llama_tokenize(vocab, text.data(), text.size(), tokens.data(), n, false, special) < 0) {
        fprintf(stderr, "error: tokenization failed\n");
        exit(1);
    }
    return tokens;
}

struct TokenScore {
    llama_token token;
    float logprob, entropy;
    int top1;
};

// Score one record; returns one entry per scored passage token.
static std::vector<TokenScore> score(llama_context * ctx, llama_batch_ext * batch, const llama_vocab * vocab,
                                     const Record & r, int max_tokens, int & n_prefix_out) {
    std::vector<llama_token> prefix = tokenize(vocab, r.prefix, true);
    std::vector<llama_token> passage = tokenize(vocab, r.passage, false);
    if ((int) passage.size() > max_tokens) passage.resize(max_tokens);
    n_prefix_out = prefix.size();
    std::vector<llama_token> tokens = prefix;
    tokens.insert(tokens.end(), passage.begin(), passage.end());
    const int n = tokens.size(), first = prefix.size();
    if (first == 0 || passage.empty()) return {};

    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch_ext_clear(batch);
    for (int i = 0; i < n; ++i) {
        const int idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            fprintf(stderr, "error: batch full at token %d of %d (increase --n-ctx)\n", i, n);
            exit(1);
        }
        const llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        // Logits at i predict token i + 1: we need positions first - 1 .. n - 2.
        llama_batch_ext_set_output_logits(batch, idx, i >= first - 1 && i <= n - 2);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "error: llama_process failed for record %s\n", r.id.c_str());
        exit(1);
    }

    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<TokenScore> out;
    for (int i = first - 1; i <= n - 2; ++i) {
        const float * logits = llama_get_logits_ith(ctx, i);
        const llama_token target = tokens[i + 1];
        float max = logits[0];
        int argmax = 0;
        for (int v = 1; v < n_vocab; ++v)
            if (logits[v] > max) { max = logits[v]; argmax = v; }
        double sum = 0, weighted = 0;  // sum of exp(l - max), sum of exp(l - max) * (l - max)
        for (int v = 0; v < n_vocab; ++v) {
            const double z = logits[v] - max, e = std::exp(z);
            sum += e;
            weighted += e * z;
        }
        const double log_z = std::log(sum);  // log normaliser, relative to max
        TokenScore s;
        s.token = target;
        s.logprob = (logits[target] - max) - log_z;
        s.entropy = log_z - weighted / sum;  // H = log Z - E[l - max]
        s.top1 = argmax == target;
        out.push_back(s);
    }
    return out;
}

int main(int argc, char ** argv) {
    std::string model_path, input_path, output_path;
    int max_tokens = 160, n_ctx = 1024, ngl = 999, repeat = 5, limit = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "error: %s needs a value\n", a.c_str()); exit(1); }
            return argv[++i];
        };
        if (a == "-m") model_path = next();
        else if (a == "-i") input_path = next();
        else if (a == "-o") output_path = next();
        else if (a == "--max-tokens") max_tokens = std::stoi(next());
        else if (a == "--n-ctx") n_ctx = std::stoi(next());
        else if (a == "-ngl") ngl = std::stoi(next());
        else if (a == "--repeat") repeat = std::stoi(next());
        else if (a == "--limit") limit = std::stoi(next());
        else { fprintf(stderr, "error: unknown argument %s\n", a.c_str()); return 1; }
    }
    if (model_path.empty() || input_path.empty() || output_path.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf -i passages.bin -o scores.tsv [--max-tokens 160] "
                        "[--n-ctx 1024] [-ngl 999] [--repeat 5] [--limit N]\n", argv[0]);
        return 1;
    }

    std::vector<Record> records = read_records(input_path);
    if (limit >= 0 && (size_t) limit < records.size()) records.resize(limit);
    fprintf(stderr, "%zu records\n", records.size());

    llama_backend_init();
    auto t0 = std::chrono::steady_clock::now();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "error: cannot load %s\n", model_path.c_str()); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx;
    cp.n_ubatch = n_ctx;
    cp.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "error: cannot create context\n"); return 1; }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "model loaded in %.1f s, vocabulary %d\n", load_s, llama_vocab_n_tokens(vocab));

    FILE * out = fopen(output_path.c_str(), "w");
    if (!out) { fprintf(stderr, "error: cannot write %s\n", output_path.c_str()); return 1; }
    fprintf(out, "id\tpos\ttoken\tlogprob\tentropy\ttop1\n");

    auto mean_logprob = [](const std::vector<TokenScore> & s) {
        double m = 0;
        for (auto & x : s) m += x.logprob;
        return s.empty() ? 0.0 : m / s.size();
    };
    std::vector<double> first_means;
    auto t1 = std::chrono::steady_clock::now();
    long n_tokens = 0;
    for (size_t k = 0; k < records.size(); ++k) {
        int n_prefix = 0;
        std::vector<TokenScore> s = score(ctx, batch, vocab, records[k], max_tokens, n_prefix);
        for (size_t j = 0; j < s.size(); ++j)
            fprintf(out, "%s\t%zu\t%d\t%.6f\t%.6f\t%d\n", records[k].id.c_str(), j, s[j].token,
                    s[j].logprob, s[j].entropy, s[j].top1);
        if ((int) k < repeat) first_means.push_back(mean_logprob(s));
        n_tokens += n_prefix + s.size() + 1;
        if ((k + 1) % 50 == 0 || k + 1 == records.size()) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            fprintf(stderr, "%zu/%zu records, %.2f s per record, %.0f tokens/s\n", k + 1, records.size(),
                    el / (k + 1), n_tokens / el);
        }
    }
    fclose(out);
    double score_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

    double max_diff = 0;
    for (size_t k = 0; k < first_means.size(); ++k) {
        int n_prefix = 0;
        double d = std::fabs(mean_logprob(score(ctx, batch, vocab, records[k], max_tokens, n_prefix)) - first_means[k]);
        if (d > max_diff) max_diff = d;
    }
    fprintf(stderr, "SUMMARY load_s=%.1f score_s=%.1f records=%zu s_per_record=%.3f repeat_check_max_diff=%.2e\n",
            load_s, score_s, records.size(), score_s / records.size(), max_diff);

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
