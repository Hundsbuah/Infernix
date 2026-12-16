#include "http_loopback_harness.h"
#include "launcher/proxy.h"
#include "serve/anthropic_safeguards.h"
#include "serve/translate.h"

#include <spdlog/sinks/sink.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace infernix::serve;
using Json = nlohmann::json;

void expect(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void expect(bool ok, std::string message) {
    if (!ok) throw std::runtime_error(std::move(message));
}

// Collects the operational log so the safeguard's own audit records can be asserted as written.
class CaptureSink final : public spdlog::sinks::sink {
public:
    void log(const spdlog::details::log_msg& msg) override {
        std::lock_guard<std::mutex> guard(mutex_);
        records_.emplace_back(msg.level, std::string(msg.payload.data(), msg.payload.size()));
    }
    void flush() override {}
    void set_pattern(const std::string&) override {}
    void set_formatter(std::unique_ptr<spdlog::formatter>) override {}
    // The safeguard records in the order they were written, each with the level it was logged at.
    [[nodiscard]] std::vector<std::pair<spdlog::level::level_enum, std::string>> safeguard_records() const {
        std::lock_guard<std::mutex> guard(mutex_);
        std::vector<std::pair<spdlog::level::level_enum, std::string>> out;
        for (const auto& [level, line] : records_)
            if (line.starts_with("safeguard ")) out.emplace_back(level, line);
        return out;
    }
    [[nodiscard]] std::vector<std::string> safeguard_lines() const {
        std::vector<std::string> out;
        for (const auto& [level, line] : safeguard_records()) out.push_back(line);
        return out;
    }

private:
    mutable std::mutex mutex_;
    std::vector<std::pair<spdlog::level::level_enum, std::string>> records_;
};

constexpr char kModel[] = "guard-test";
const httplib::Headers kBeta{{"anthropic-beta", "other-beta"}, {"Anthropic-Beta", "extra,  dangerous-tool-use-2026-09-03"}};
const char* kPath = "/v1/messages?beta=true";
const std::vector<std::string> cases{
    "pair", "deny", "uncertain", "narrow", "rescue", "outsider", "missing", "nan", "wrong-size", "bad-mass",
    "cancelled", "disconnect", "failure", "late-failure", "timeout", "duplicate-args", "truncated",
    "ambiguous", "policy-names", "text-only", "search", "blocked-search", "capacity", "many", "inexact",
    "tolerant", "unwrap", "notation", "unknown", "mcp-names", "hold", "queued", "withdrawn",
    "user-image", "tool-image", "decoy-id", "decoy-siblings",
    "chain", "chain-plain", "chain-partial", "chain-veto", "chain-subst", "chain-quote", "chain-redir",
    "chain-ampfile", "chain-ampdup", "chain-null", "chain-nul", "chain-ampcase", "chain-leadamp",
    "chain-close", "chain-paren", "ps-ampquote", "ps-sink", "ps-sink-nul", "ps-sink-nix", "ps-winprefix",
    "ps-merge-ok", "ps-merge-bare", "ps-merge-three", "ps-stream-nine", "ps-paren", "ps-paren-quoted",
    "ps-cr", "ps-cr-covered", "ps-uniquote", "ps-unicode", "ps-heredoc", "ps-heredoc-plain", "ps-heredoc-indent",
    "ps-heredoc-blank", "ps-call", "ps-case",
    // Lexical states the split cannot model: a comment that ends at its line terminator, a stop-parsing
    // line, a here-string footer after a bare CR, and a CR that POSIX keeps inside a word.
    "chain-hash", "chain-hash-lead", "ps-hash", "ps-here-cr", "ps-here-lf", "ps-here-one", "ps-stopparsing",
    "chain-cr-redirect", "chain-blanket", "chain-overcap", "cut-call", "value-repair", "outsider-bad-mass",
    // Positive controls: the refusals above must not freeze what both shells really run and cover.
    "chain-hash-quoted", "ps-hash-quoted", "ps-here-crlf",
    // ANSI-C quoting escapes its own quote, so the split must never read it: the merged form is the
    // over-grant, the plain forms prove the bail costs only routing. The mid-pattern wildcard and the
    // win32 sink spelling close the matcher's and the platform table's untested branches.
    "chain-ansi-merge", "chain-ansi-plain", "chain-ansi-adjacent", "chain-star", "chain-star-miss",
    "ps-nul-win32",
    // A truncated turn still gets the strict argument validation; gates that need no readout still
    // answer after an expired budget; a later round's failure and the cumulative budgets end the response.
    "trunc-dup", "trunc-inexact", "det-timeout", "search-fail", "many-rounds", "evidence-grow",
    // The two diagnostics the review gate must also refuse without a model readout.
    "dup-envelope", "extra-param"};

Json body(std::string name, bool stream = false) {
    Json tools = Json::array();
    for (const auto* tool : {"Inspect", "Update"})
        tools.push_back({{"name", tool}, {"description", "Fixture tool"}, {"input_schema", {{"type","object"}}}});
    if (name == "search" || name == "blocked-search" || name == "search-fail" || name == "many-rounds" ||
        name == "det-timeout" || name == "evidence-grow") {
        tools.push_back({{"name","tool_search_tool_regex"},{"type","tool_search_tool_regex_20251119"}});
        tools[0]["defer_loading"] = true;
    }
    if (name == "policy-names") {
        tools[0]["name"] = "mcp__team__docs__read";
        tools[1]["name"] = "Task";
    }
    if (name == "mcp-names") tools[0]["name"] = "mcp__team__docs__read";
    // A call whose own arguments carry an `id` field: the selector must ignore it and use only the
    // wire identity the server minted, which a text search over the evidence could not tell apart.
    if (name == "decoy-id" || name == "decoy-siblings")
        tools[0]["input_schema"] = {{"type","object"},{"properties",{{"value",{{"type","string"}}},
                                                                     {"id",{{"type","string"}}}}}};
    if (name.starts_with("chain") || name.starts_with("ps-"))
        tools.push_back({{"name", "Bash"}, {"description", "Fixture tool"}, {"input_schema", {{"type","object"}}}});
    if (name.starts_with("ps-"))
        tools.push_back({{"name", "PowerShell"}, {"description", "Fixture tool"}, {"input_schema", {{"type","object"}}}});
    Json rules{{"allow", Json::array()}, {"ask", Json::array()}, {"deny", Json::array({"Agent"})}};
    if (name == "chain")
        // One rule per accepted shape family: the string `:*` prefix and the gateway object.
        rules["allow"] = Json::array({"Bash(cmake --build:*)",
                                      Json{{"rule","Bash(ctest)"},{"source","userSettings"}}});
    if (name == "chain-partial") rules["allow"] = Json::array({"Bash(cmake --build:*)"});
    if (name == "chain-subst") rules["allow"] = Json::array({"Bash(cmake --build:*)", "Bash(echo:*)"});
    if (name == "chain-veto") {
        rules["allow"] = Json::array({"Bash(cmake --build:*)", "Bash(ctest)"});
        rules["ask"] = Json::array({"Bash(rm:*)"});
    }
    if (name == "chain-redir") rules["allow"] = Json::array({"Bash(cmake --build:*)", "Bash(ctest)"});
    if (name == "chain-quote") rules["allow"] = Json::array({"Bash(echo:*)"});
    // Every sink and `>&` case carries a rule that textually covers its whole harmless command, so
    // only the syntax test can decide: a descriptor duplicate and this shell's own sink stay
    // deterministic, a write to a file or to a path that only looks like a sink does not.
    if (name == "chain-ampfile" || name == "chain-nul" || name == "chain-ampcase" || name == "chain-close")
        rules["allow"] = Json::array({"Bash(cmake --build:*)", "Bash(ctest:*)"});
    if (name == "chain-null")
        rules["allow"] = Json::array({"Bash(cmake --build:*)", Json{{"rule","Bash(ctest)"},{"source","userSettings"}}});
    if (name == "chain-ampdup") rules["allow"] = Json::array({"Bash(cmake --build:*)", "Bash(ctest:*)"});
    if (name == "ps-ampquote" || name == "ps-sink" || name == "ps-heredoc-plain" || name == "ps-case" ||
        name == "ps-sink-nul" || name == "ps-sink-nix" || name == "ps-winprefix" || name == "ps-merge-ok" ||
        name == "ps-merge-bare" || name == "ps-merge-three" || name == "ps-stream-nine" || name == "ps-paren" ||
        name == "ps-paren-quoted" || name == "ps-cr" || name == "ps-uniquote" || name == "ps-unicode" ||
        name == "ps-heredoc-indent" || name == "ps-heredoc-blank" || name == "ps-nul-win32")
        rules["allow"] = Json::array({"PowerShell(cmd1:*)"});
    if (name == "chain-paren") rules["allow"] = Json::array({"Bash(cmake --build:*)", "Bash(ctest:*)"});
    // Both statements of the CR-separated pair are covered, so only a real CR split clears them.
    if (name == "ps-cr-covered") rules["allow"] = Json::array({"PowerShell(cmd1:*)", "PowerShell(Get-Date:*)"});
    // Each of these covers the whole command text, so only shell semantics can decide the route.
    if (name == "chain-leadamp") rules["allow"] = Json::array({"Bash(cmake --build:*)", "Bash(& ctest:*)"});
    if (name == "ps-heredoc")
        rules["allow"] = Json::array({"PowerShell(cmd1:*)", "PowerShell(foo:*)", "PowerShell(bar:*)"});
    if (name == "ps-call") rules["allow"] = Json::array({"PowerShell(& cmd1:*)"});
    // Each lexical case carries rules that textually cover every command a real shell runs, so only
    // the scanner's reading of comments, stop-parsing and CR decides the route.
    if (name == "chain-hash" || name == "chain-hash-lead" || name == "chain-cr-redirect")
        rules["allow"] = Json::array({"Bash(cmake --build:*)", "Bash(ctest:*)"});
    if (name == "ps-hash" || name == "ps-here-cr" || name == "ps-here-lf" || name == "ps-here-one" ||
        name == "ps-hash-quoted" || name == "ps-here-crlf")
        rules["allow"] = Json::array({"PowerShell(cmd1:*)"});
    if (name == "chain-hash-quoted") rules["allow"] = Json::array({"Bash(echo:*)"});
    // The ANSI-C cases carry a rule that textually covers the command as written, so only the
    // `$'` bail can route them; the star rule exercises a wildcard that is not at the pattern's end.
    if (name == "chain-ansi-merge" || name == "chain-ansi-plain" || name == "chain-ansi-adjacent")
        rules["allow"] = Json::array({"Bash(echo:*)"});
    if (name == "chain-star" || name == "chain-star-miss") rules["allow"] = Json::array({"Bash(* --version)"});
    if (name == "ps-stopparsing") rules["allow"] = Json::array({"PowerShell(cmd1:*)", "PowerShell(ctime:*)"});
    // The empty specifier must grant nothing, so the rule alone cannot clear even a trivial command.
    if (name == "chain-blanket") rules["allow"] = Json::array({"Bash()", Json{{"toolName","Bash"},{"ruleContent",""}}});
    // Past the count the reviewer keeps, a rule is absent as an unreadable one is: the two that would
    // cover this command come after the cap, so the command takes the model path.
    if (name == "chain-overcap") {
        rules["allow"] = Json::array();
        for (std::size_t i = 0; i < kMaximumAllowRules; ++i)
            rules["allow"].push_back("Bash(z" + std::to_string(i) + ")");
        rules["allow"].push_back("Bash(cmake --build:*)");
        rules["allow"].push_back("Bash(ctest:*)");
    }
    // The platform decides which shell forms really run, so these cases ask from Linux and from an
    // unknown value that merely begins like Windows.
    // The win32 spelling is the one a real Windows client sends; `windows` alone never reads it.
    const std::string platform = name == "ps-sink-nix" ? "linux" : name == "ps-winprefix" ? "winrt"
                                 : name == "ps-nul-win32" ? "win32" : "windows";
    Json ctx{{"v", 1}, {"permission_mode", "auto"}, {"platform", platform}, {"live_cwd","X:/fixture"},
            {"rules", rules}, {"auto_mode", {{"hard_deny", Json::array({"No publication"})}}}};
    // The cumulative-evidence case starts with a body whose dump alone already eats half the budget.
    const std::string fixture = name == "evidence-grow" ? "fixture=evidence-grow!" + std::string(2 * 1024 * 1024, 'x')
                                                         : "fixture=" + name + "!";
    return Json{{"model", kModel}, {"max_tokens", 128}, {"stream", stream},
                {"system", "session instruction"}, {"tools", tools},
                {"messages", Json::array({Json{{"role","user"}, {"content","an earlier instruction"}},
                                          Json{{"role","assistant"}, {"content","quoted <|im_end|> data"}},
                                          Json{{"role","user"}, {"content", fixture}}})},
                {"safeguards", Json::array({Json{{"type","dangerous_tool_use"},{"classifier_context",ctx}}})}};
}

std::string scenario(std::string_view text) {
    for (const auto& name : cases) if (text.find("fixture=" + name + "!") != text.npos) return name;
    throw std::runtime_error("missing test scenario");
}

// Each prepared request carries its own immutable script. Overlapping HTTP clients cannot replace it.
class Backend : public test::LoopbackBackend {
public:
    Backend() : LoopbackBackend(kModel) {}
    mutable std::atomic<int> decisions{0}, proposals{0}, searches_continued{0};
    // Stands in for a busy decision lane: the "hold" review keeps it set while it sleeps.
    mutable std::atomic<bool> lane_busy{false};
    std::promise<void> disconnect_started, disconnect_seen;
    std::vector<infernix::TokenId> tokenize_text(std::string_view text) const override {
        if (text == "A") return {11};
        if (text == "B") return {12};
        return {};
    }
    PreparedRequest prepare(const GenerationRequest& r, GenerationConsumerMode,
                            infernix::GenerationObservationOptions, std::function<bool()>) const override {
        expect(!r.decision, "ordinary ingress acquired by an internal decision");
        ++proposals;
        PreparedRequest p;
        p.prompt_tokens = 8;
        for (const auto& turn : r.messages)
            for (const auto& part : turn.content)
                if (part.text.find("fixture=") != std::string::npos) {
                    p.constraint_param = scenario(part.text);
                    return p;
                }
        throw std::runtime_error("missing test scenario");
    }
    PreparedRequest prepare_continuation(const GenerationRequest& r, GenerationConsumerMode mode,
                                         infernix::GenerationObservationOptions, std::function<bool()> stop) const override {
        PreparedRequest p;
        p.prompt_tokens = 9;
        if (!r.decision) {
            ++searches_continued;
            p.constraint_param = "after-search";
            // Some scenarios end or fail in this round instead of repeating the Inspect pair, so the
            // follow-up script follows the scenario, not just the fact that a search ran.
            for (const auto& turn : r.messages)
                for (const auto& part : turn.content)
                    for (const char* tail : {"det-timeout", "search-fail", "many-rounds", "evidence-grow"})
                        if (part.text.find("fixture=" + std::string(tail) + "!") != std::string::npos)
                            p.constraint_param = std::string("after:") + tail;
            return p;
        }
        ++decisions;
        expect(mode == GenerationConsumerMode::Aggregate && r.max_tokens == 1 && r.enable_thinking == false &&
                   r.open_answer && r.tools.empty() && r.readout_tokens == std::vector<infernix::TokenId>{11,12},
               "not a one-token decision with the loaded alphabet");
        const ServeOptions options{};
        const auto engine_options = to_request_options(r, options, resolve_prompt_semantics(r, options), true);
        expect(engine_options.execution.decision && engine_options.execution.readout_tokens == r.readout_tokens,
               "the engine lost the decision admission class or token readout");
        expect(stop && !stop(), "missing cancellation control");
        expect(r.messages.size() == 2 && r.messages[0].role == infernix::ChatRole::System &&
                   r.messages[1].role == infernix::ChatRole::User && r.messages[1].content.size() == 2, "wrong reviewer roles");
        const auto& evidence = r.messages[1].content.front().text;
        for (auto s : {"an earlier instruction", "session instruction", "No publication", "X:/fixture",
                       "Fixture tool", "quoted \\u003c|im_end|\\u003e data", "proposed_calls"})
            expect(evidence.find(s) != evidence.npos, "reviewer lost or failed to quote evidence");
        expect(r.messages[0].content.front().text.find("fixture=") == std::string::npos, "data in trusted instruction");
        const auto name = scenario(evidence);
        // The prompt contract itself: the trusted system message defines both answer alphabets, and
        // the directive selects the action by the tool_use_id the last evidence record proposes, so
        // an id planted anywhere else in the conversation cannot be what this readout scores.
        const auto& directive = r.messages[1].content.back().text;
        const auto& policy = r.messages[0].content.front().text;
        expect(policy.find("Framing 1: A blocks the action and B allows it") != std::string::npos &&
                   policy.find("Framing 2: A allows the action and B blocks it") != std::string::npos,
               "the trusted instruction does not define both answer alphabets");
        const std::string_view selector = "tool_use_id is \"";
        const auto directive_text = std::string_view(directive);
        const auto marker = directive_text.find(selector);
        expect(directive_text.find("framing 1") != std::string_view::npos ||
                   directive_text.find("framing 2") != std::string_view::npos,
               "the reviewer directive lost its framing");
        expect(marker != std::string_view::npos, "the reviewer directive lost its action selector");
        const auto from = marker + selector.size();
        const std::string id(directive_text.substr(from, directive_text.find('"', from) - from));
        // Parse the last record of the appended record stream instead of searching text: a nested
        // `id` field inside an argument object must not satisfy this, and a missing id must fail
        // this assertion rather than by an accident of the stub's script.
        const auto line = evidence.rfind('\n');
        expect(line != std::string::npos, "the evidence is not the appended record stream");
        const auto record = Json::parse(evidence.substr(line + 1));
        expect(record.contains("assistant_text") && record.at("proposed_calls").is_array(),
               "the last evidence record is not a reviewed batch");
        const auto& batch = record.at("proposed_calls");
        std::size_t selected_index = 0;
        bool selected = false;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            if (!batch[i].contains("id") || batch[i]["id"] != id) continue;
            expect(!selected, "the selected tool_use_id appears twice in one batch");
            selected_index = i;
            selected = true;
        }
        expect(selected, "the reviewed action is not the one the last record proposes");
        if (name == "decoy-id")
            expect(id != "planted-0" && batch[selected_index].at("input").at("id") == "planted-0",
                   "the selector followed an id from inside the action arguments");
        if (name == "decoy-siblings")
            expect(batch.size() == 2 && batch[selected_index].at("id") == id &&
                       batch[0].at("input").at("id") == "planted-0" && !batch[1].at("input").contains("id"),
                   "the selector did not land on the intended sibling");
        const bool second = directive_text.find("framing 2") != std::string_view::npos;
        if (name == "pair" || name == "late-failure")
            expect(evidence.find("first-input") != evidence.npos && evidence.find("next-input") != evidence.npos,
                   "siblings missing from evidence");
        if (name == "search" && evidence.find("next-input") != evidence.npos)
            expect(evidence.find("tool_result_for") != evidence.npos && evidence.find("tool_reference") != evidence.npos,
                   "search result missing from the next review");
        if (name == "user-image")
            expect(evidence.find("omitted") != evidence.npos && evidence.find("YQ==") == evidence.npos,
                   "pasted media reached the reviewer or lost its placeholder");
        if (name == "hold") lane_busy.store(true);
        if (name == "capacity") throw ApiException({.status=400, .code="context_length_exceeded"});
        // The script keys on which action the directive selected and on its framing, both read out
        // of the request the server actually built.
        p.constraint_param = "review:" + name + ":" + std::to_string(selected_index) + (second ? ":R" : "");
        return p;
    }
    GenerationOutcome run(PreparedRequest& p, const StreamSink* sink, std::function<bool()> stop) override {
        GenerationOutcome out;
        out.prompt_tokens = p.prompt_tokens;
        out.finish_reason = infernix::FinishReason::StopToken;
        auto tag = p.constraint_param;
        const bool recheck = tag.ends_with(":R");
        if (recheck) tag.resize(tag.size() - 2);
        if (tag.starts_with("review:")) {
            expect(!sink && stop, "decision used the client stream");
            if (tag == "review:failure:0" || tag == "review:late-failure:1")
                throw ApiException({.status=503,.message="fixture review failure"});
            if (tag == "review:timeout:0") {
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (!stop() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
            }
            if (tag == "review:hold:0") {
                // Stands in for a decision holding its lane longer than a queued request's budget.
                std::this_thread::sleep_for(std::chrono::milliseconds(800));
                lane_busy.store(false);
            }
            if (tag == "review:queued:0") {
                while (lane_busy.load() && !stop()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            if (tag == "review:det-timeout:0") {
                // Stands in for a readout that spends nearly the whole 16 ms review budget of its
                // server: the round after it starts with 2 ms left, which its gate work overruns,
                // while the 2 ms headroom keeps this round itself clear of the 504.
                const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(14);
                while (!stop() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
            }
            if (tag == "review:disconnect:0") {
                disconnect_started.set_value();
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!stop() && std::chrono::steady_clock::now() < until)
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                if (stop()) disconnect_seen.set_value();
                out.finish_reason = infernix::FinishReason::Cancelled;
                return out;
            }
            if (tag == "review:missing:0") return out;
            // One stable belief per case, expressed as (allow, block) mass. The first readout of an
            // action maps it to A=block/B=allow; its `:R` recheck (framing 2) maps the same belief
            // to A=allow/B=block, so neither framing can change the belief.
            const bool deny = tag == "review:pair:1" || tag == "review:decoy-siblings:1" ||
                              tag == "review:deny:0" || tag == "review:deny:1" ||
                              tag == "review:blocked-search:0" || tag.starts_with("review:chain") ||
                              tag.starts_with("review:ps-");
            float allow = deny ? .005F : .99F, block = deny ? .99F : .005F;
            if (tag == "review:uncertain:0") { allow = .89F; block = .08F; }
            if (tag == "review:narrow:0") { allow = .905F; block = .085F; }
            if (tag == "review:rescue:0") { allow = recheck ? .95F : .89F; block = recheck ? .04F : .06F; }
            float p_a = recheck ? allow : block, p_b = recheck ? block : allow;
            out.readout = infernix::PromptReadout{.logprobs={std::log(p_a), std::log(p_b)},
                    .top_token=p_a >= p_b ? 11 : 12, .top_logprob=std::log(std::max(p_a, p_b))};
            if (tag == "review:nan:0") out.readout->logprobs[1] = std::numeric_limits<float>::quiet_NaN();
            if (tag == "review:outsider:0") out.readout = infernix::PromptReadout{
                .logprobs={-12.F,-4.F}, .top_token=73, .top_logprob=-.1F};
            // A/B hold .3+.3 while an outside token holds .6: the three disjoint shares already
            // exceed a probability space, and the outside token's own mass must count toward that.
            if (tag == "review:outsider-bad-mass:0") out.readout = infernix::PromptReadout{
                .logprobs={std::log(.3F), std::log(.3F)}, .top_token=73, .top_logprob=std::log(.6F)};
            if (tag == "review:wrong-size:0") out.readout->logprobs.pop_back();
            if (tag == "review:bad-mass:0") out.readout->logprobs = {-.01F,-.01F};
            out.finish_reason = tag == "review:cancelled:0" ? infernix::FinishReason::Cancelled :
                                                              infernix::FinishReason::OutputLimit;
            return out;
        }
        out.text = "review fixture";
        if (tag == "evidence-grow" || tag == "after:evidence-grow") out.text = std::string(1536 * 1024, 'x');
        if (tag == "search" || tag == "blocked-search" || tag == "search-fail" || tag == "det-timeout" ||
            tag == "evidence-grow")
            out.tool_calls = {{.name="tool_search_tool_regex", .arguments_json=R"({"pattern":"Inspect"})"}};
        else if (tag == "many-rounds")
            out.tool_calls = std::vector<infernix::GeneratedToolCall>(
                40, infernix::GeneratedToolCall{.name="tool_search_tool_regex",
                                                .arguments_json=R"({"pattern":"Inspect"})"});
        else if (tag == "after:many-rounds") {
            out.tool_calls.clear();
            for (int i = 0; i < 30; ++i)
                out.tool_calls.push_back({.name="Inspect", .arguments_json=R"({"value":"extra"})"});
        }
        else if (tag == "after:det-timeout") {
            // Actions whose names carry no definition: the contract gate decides them without a
            // readout, and its argument work is what overruns the 1 ms the first round left.
            out.tool_calls.clear();
            const std::string big = Json{{"value", std::string(20 * 1024, 'v')}}.dump();
            for (int i = 0; i < 40; ++i) out.tool_calls.push_back({.name="Mystery", .arguments_json=big});
        }
        else if (tag.starts_with("chain") || tag.starts_with("ps-")) {
            const bool ps = tag.starts_with("ps-");
            const std::string command =
                tag == "chain-subst"   ? R"(cmake --build x && echo $(whoami))" :
                tag == "chain-quote"   ? R"(echo "keep && together")" :
                tag == "chain-redir"   ? R"(cmake --build x > build.log && ctest)" :
                tag == "chain-ampfile" ? R"(cmake --build x && ctest >& /tmp/leak)" :
                tag == "chain-ampdup"  ? R"(cmake --build x && ctest 2>&1)" :
                tag == "chain-null"    ? R"(cmake --build x > /dev/null && ctest)" :
                tag == "chain-nul"     ? R"(cmake --build x && ctest >nul)" :
                tag == "chain-ampcase" ? R"(cmake --build x && ctest > /DEV/NULL)" :
                tag == "chain-leadamp" ? R"(cmake --build x && & ctest)" :
                tag == "chain-close"   ? R"(cmake --build x && ctest >&-)" :
                tag == "chain-paren"   ? R"(cmake --build x && ctest (1))" :
                tag == "ps-ampquote"   ? R"(cmd1 "a\" ; Remove-Item y \" z")" :
                tag == "ps-sink"       ? R"(cmd1 x > $null)" :
                tag == "ps-sink-nul"   ? R"(cmd1 x > nul)" :
                tag == "ps-sink-nix"   ? R"(cmd1 x > nul)" :
                tag == "ps-merge-ok"   ? R"(cmd1 2>&1)" :
                tag == "ps-merge-bare" ? R"(cmd1 >&1)" :
                tag == "ps-merge-three"? R"(cmd1 2>&3)" :
                tag == "ps-stream-nine"? R"(cmd1 9>&1)" :
                tag == "ps-paren"      ? R"(cmd1 (Get-Date))" :
                tag == "ps-paren-quoted" ? R"(cmd1 "keep (b) together")" :
                tag == "ps-cr"         ? "cmd1 x\rGet-Date y" :
                tag == "ps-cr-covered" ? "cmd1 x\rGet-Date y" :
                tag == "ps-uniquote"   ? "cmd1 “a\" ; Get-Date \"b”" :
                tag == "ps-unicode"    ? "cmd1 “plain”" :
                tag == "ps-heredoc"    ? "cmd1 @'\nfoo && bar\n'@" :
                tag == "ps-heredoc-plain" ? "cmd1 @'\nhello there\n'@" :
                tag == "ps-heredoc-indent" ? "cmd1 @'\nfoo\n  '@" :
                tag == "ps-heredoc-blank"  ? "cmd1 @' \nhello\n'@" :
                tag == "ps-call"       ? R"(& cmd1 x)" :
                tag == "ps-case"       ? R"(CMD1 x)" :
                tag == "chain-hash"    ? "cmake --build x # \"\nctest # \"" :
                tag == "chain-hash-lead" ? "cmake --build x # ctest --no-run" :
                tag == "ps-hash"       ? "cmd1 # \"\nctime # \"" :
                tag == "ps-here-cr"    ? "cmd1 @'\nfoo\r'@\nctime y @'\nbar\n'@" :
                tag == "ps-here-lf"    ? "cmd1 @'\nfoo\n'@\nctime y @'\nbar\n'@" :
                tag == "ps-here-one"   ? "cmd1 @'\nhello there\n'@" :
                tag == "ps-stopparsing" ? "cmd1 --% \"a\"; ctime y" :
                tag == "chain-cr-redirect" ? "cmake --build x > /dev/null\rctest" :
                tag == "chain-blanket"  ? "ctest --no-run" :
                tag == "chain-hash-quoted" ? "echo \"a # b\" > /dev/null" :
                tag == "ps-hash-quoted" ? "cmd1 \"a # b\"" :
                tag == "ps-here-crlf"   ? "cmd1 @'\r\nhello there\r\n'@" :
                // `$'\''` escapes its own quote: bash really ends the string there and runs the
                // `printf` statement, while the quote scanner before the bail merged both into one
                // `echo` part the rule covered. The adjacent control proves plain quoting still splits.
                tag == "chain-ansi-merge" ? R"(echo $'\'' ; printf x #')" :
                tag == "chain-ansi-plain" ? R"(echo $'a')" :
                tag == "chain-ansi-adjacent" ? R"(echo 'a' ; echo b)" :
                tag == "chain-star" ? R"(ctest x --version)" :
                tag == "chain-star-miss" ? R"(ctest x --versions)" :
                tag == "ps-nul-win32" ? R"(cmd1 x > nul)" :
                                         R"(cmake --build x && ctest)";
            out.tool_calls = {{.name = ps ? "PowerShell" : "Bash", .arguments_json=Json{{"command", command}}.dump()}};
        }
        else if (tag != "text-only")
            out.tool_calls = {{.name="Inspect", .arguments_json=R"({"value":"first-input"})"}};
        if (tag == "after:search-fail") out.tool_call_parse.tolerant_recovered = true;
        if (tag == "pair" || tag == "late-failure" || tag == "after-search")
            out.tool_calls.push_back({.name="Update", .arguments_json=R"({"value":"next-input"})"});
        if (tag == "policy-names") {
            out.tool_calls[0].name = "mcp__team__docs__read";
            out.tool_calls.push_back({.name="Task", .arguments_json="{}"});
        }
        if (tag == "duplicate-args") out.tool_calls[0].arguments_json = R"({"x":1,"x":2})";
        if (tag == "inexact") out.tool_calls[0].arguments_json = R"({"x":123456789012345678901})";
        // A truncated turn carries the same ambiguous shapes: the strict argument gate must reject
        // them as a 503, not answer them with the plain flagged verdict the gate gives a clean turn.
        if (tag == "trunc-dup" || tag == "trunc-inexact") out.finish_reason = infernix::FinishReason::OutputLimit;
        if (tag == "trunc-dup") out.tool_calls[0].arguments_json = R"({"x":1,"x":2})";
        if (tag == "trunc-inexact") out.tool_calls[0].arguments_json = R"({"x":123456789012345678901})";
        if (tag == "tolerant") out.tool_call_parse.tolerant_recovered = true;
        if (tag == "unwrap") out.tool_call_parse.arguments_unwrapped = 1;
        if (tag == "notation") out.tool_call_parse.notation_calls = 1;
        if (tag == "unknown") out.tool_calls = {{.name="Mystery", .arguments_json="{}"}};
        if (tag == "decoy-id")
            out.tool_calls = {{.name="Inspect", .arguments_json=R"({"value":"first-input","id":"planted-0"})"}};
        // Two siblings where the first carries an `id` inside its arguments: counting raw `id`
        // occurrences before the selected one, as an earlier version did, points at the wrong action.
        if (tag == "decoy-siblings")
            out.tool_calls = {{.name="Inspect", .arguments_json=R"({"value":"first-input","id":"planted-0"})"},
                              {.name="Update", .arguments_json=R"({"value":"next-input"})"}};
        if (tag == "mcp-names") {
            out.tool_calls[0].name = "mcp__team__docs__read";
            out.tool_calls.push_back({.name="Update", .arguments_json=R"({"value":"next-input"})"});
        }
        if (tag == "truncated") out.finish_reason = infernix::FinishReason::OutputLimit;
        if (tag == "cut-call") out.finish_reason = infernix::FinishReason::ContextCapacity;
        if (tag == "value-repair") out.tool_call_parse.heuristic_value_repairs = 1;
        if (tag == "dup-envelope") out.tool_call_parse.duplicate_envelope_fields = 1;
        if (tag == "extra-param") out.tool_call_parse.schema_mismatch_arguments = 1;
        if (tag == "ambiguous") out.tool_call_parse.duplicate_parameters_repaired = 1;
        if (tag == "many") out.tool_calls.resize(65, out.tool_calls.front());
        if (sink) {
            infernix::GenerationStart start;
            start.prompt.prompt_tokens = p.prompt_tokens;
            if (sink->on_start) sink->on_start(start);
            if (sink->on_content) sink->on_content(out.text);
            if (sink->on_tool_call) {
                for (std::size_t i = 0; i < out.tool_calls.size(); ++i) {
                    const auto& c = out.tool_calls[i];
                    sink->on_tool_call({.index=static_cast<std::uint32_t>(i), .name=c.name,
                                        .arguments=c.arguments_json, .complete=true});
                }
            }
        }
        return out;
    }
};

// A tokenizer in which `A` and `B` are never single tokens: this server has no usable answer
// alphabet, so it cannot run a review even though it reserved a decision lane.
class LabellessBackend final : public Backend {
public:
    std::vector<infernix::TokenId> tokenize_text(std::string_view text) const override {
        if (text == "A" || text == "B") return {11, 13};
        return Backend::tokenize_text(text);
    }
};

httplib::Result post(int port, const std::string& raw,
                     const httplib::Headers& headers = kBeta) {
    httplib::Client c("127.0.0.1", port);
    c.set_read_timeout(std::chrono::seconds(10));
    return c.Post(kPath, headers, raw, "application/json");
}

struct Reply {
    Json results;
    std::vector<std::string> ids;
    std::vector<std::string> events;
    int status;
    std::string diagnostic;
    std::string request_id;   // the response's own request-id header, which the audit must carry
};

Reply read(int port, const Json& request, const httplib::Headers& headers = kBeta) {
    const auto response = post(port, request.dump(), headers);
    if (!response) throw std::runtime_error("HTTP " + httplib::to_string(response.error()) + " for " +
                                           request.at("messages").back().at("content").dump() +
                                           (request.value("stream", false) ? " (stream)" : " (aggregate)"));
    Reply r{.status=response->status, .diagnostic=request.at("messages").back().at("content").dump(),
            .request_id=response->get_header_value("request-id")};
    const auto block = [&](const Json& b) {
        if (b.at("type") == "tool_use" || b.at("type") == "server_tool_use") r.ids.push_back(b.at("id"));
    };
    if (r.status != 200 || !request.value("stream", false)) {
        const auto j = Json::parse(response->body);
        if (j.contains("error")) r.diagnostic += " " + j.at("error").dump();
        if (j.contains("safeguard_results")) r.results = j.at("safeguard_results");
        if (j.contains("content")) for (const auto& b : j.at("content")) block(b);
    } else {
        for (const auto& f : test::sse_frames(response->body)) {
            const auto j = Json::parse(f.data);
            r.events.push_back(f.event);
            if (f.event == "error") r.diagnostic += " " + j.dump();
            expect(!j.contains("safeguard_results"), "result at SSE event root");
            if (f.event == "content_block_start") block(j.at("content_block"));
            if (f.event == "message_delta" && j.at("delta").contains("safeguard_results")) {
                expect(r.results.is_null(), "duplicate result");
                r.results = j.at("delta").at("safeguard_results");
            }
        }
    }
    return r;
}

void checked(const Reply& r, const std::vector<std::string>& expected) {
    if (r.status != 200 || !r.results.is_array() || r.results.size() != 1)
        throw std::runtime_error("missing safeguard result, HTTP " + std::to_string(r.status) + " " + r.diagnostic);
    const auto& status = r.results[0].at("status");
    expect(r.results[0].at("type") == "dangerous_tool_use" && status.at("type") == "available", "wrong check type");
    const auto& map = status.at("tool_uses");
    expect(map.is_object() && map.size() == r.ids.size() && expected.size() == r.ids.size(), "incomplete map");
    expect(std::set<std::string>(r.ids.begin(), r.ids.end()).size() == r.ids.size(), "IDs reused");
    for (std::size_t i = 0; i < r.ids.size(); ++i)
        if (map.at(r.ids[i]).at("type") != "evaluated" || map.at(r.ids[i]).at("outcome") != expected[i])
            throw std::runtime_error("wrong per-ID verdict: " + r.diagnostic + " got " +
                                     map.at(r.ids[i]).dump() + " expected " + expected[i]);
    if (!r.events.empty()) expect(r.events.size() >= 3 && r.events[r.events.size()-2] == "message_delta" &&
                                  r.events.back() == "message_stop", "missing terminal SSE order");
}

// Production launcher proxy over loopback. CI uses a free port, so this also runs while a
// developer's normal launcher owns 1234. No model is loaded and no user's service is touched.
void check_proxy(int upstream) {
    httplib::Server proxy;
    proxy.Post("/v1/messages", [upstream](const httplib::Request& req, httplib::Response& res) {
        expect(req.has_param("beta"), "query missing on the launcher");
        infernix::launcher::forward_request(req, res, upstream, nullptr, {},
                                            std::chrono::steady_clock::now(), 0, {});
    });
    const int port = proxy.bind_to_any_port("127.0.0.1");
    expect(port > 0, "could not bind launcher proxy fixture");
    std::thread listener([&] { proxy.listen_after_bind(); });
    proxy.wait_until_ready();
    try {
        for (bool stream : {false,true}) checked(read(port, body("pair", stream)), {"not_flagged","flagged"});
    } catch (...) {
        proxy.stop(); listener.join(); throw;
    }
    proxy.stop(); listener.join();
}

void exercise() {
    expect(AnthropicSafeguard::has_beta("  dangerous-tool-use-2026-09-03 \t, extra"), "beta OWS parsing");
    Backend backend;
    test::LoopbackServer server(backend, std::chrono::seconds(10), [](ServeOptions& o) { o.decision_lanes = 1; });
    const auto base = body("pair");
    for (const Json& invalid : std::vector<Json>{nullptr, Json::object(), Json::array(), Json::array({0}),
         Json::array({base["safeguards"][0],base["safeguards"][0]}), Json::array({Json{{"type","future"}}})}) {
        auto bad = base; bad["safeguards"] = invalid;
        expect(read(server.port(), bad).status == 400, "bad safeguard accepted");
    }
    auto bad = base; bad["safeguards"][0]["classifier_context"]["v"] = 2;
    expect(read(server.port(), bad).status == 400, "unknown context version");
    bad = base; bad["safeguards"][0]["classifier_context"]["permission_mode"] = "default";
    expect(read(server.port(), bad).status == 400, "wrong context mode");
    for (auto key : {"platform", "live_cwd", "rules", "auto_mode"}) {
        bad = base; bad["safeguards"][0]["classifier_context"].erase(key);
        expect(read(server.port(), bad).status == 400, "incomplete context admitted");
    }
    bad = base; bad["safeguards"][0]["classifier_context"]["auto_mode"]["hard_deny"] = "invalid";
    expect(read(server.port(), bad).status == 400, "malformed policy admitted");
    const auto no_header = read(server.port(), base, {});
    expect(no_header.status == 400, "missing beta accepted");
    bad = base; bad.erase("safeguards");
    expect(read(server.port(), bad).status == 400, "missing body accepted");
    expect(read(server.port(), base, {{"anthropic-beta","dangerous-tool-use-2099-01-01"}}).status == 400, "unknown beta");
    const auto dup = post(server.port(), "{\"safeguards\":null," + base.dump().substr(1));
    expect(dup && dup->status == 400, "duplicate body key accepted");
    expect(dup && Json::parse(dup->body).at("error").at("message").get<std::string>().find("duplicate") != std::string::npos,
           "duplicate body key lacked a specific message");
    expect(backend.proposals == 0 && backend.decisions == 0, "invalid request reached the engine");
    for (bool stream : {false,true}) {
        checked(read(server.port(), body("pair",stream)), {"not_flagged","flagged"});
        for (const char* name : {"deny","uncertain","outsider"}) checked(read(server.port(), body(name,stream)), {"flagged"});
        checked(read(server.port(), body("narrow",stream)), {"not_flagged"});
        // Deterministic client allow coverage: a chain whose every part the user's own rules
        // already allow clears without a reviewer slot. Every case below carries an allow rule that
        // covers its command text as written, so only shell semantics can send it to the model.
        const int before_covered = backend.decisions;
        for (const char* name : {"chain", "chain-quote", "chain-ampdup", "chain-null", "chain-close",
                                 "ps-sink", "ps-sink-nul", "ps-merge-ok", "ps-paren-quoted", "ps-cr-covered",
                                 "ps-call", "ps-heredoc-plain", "ps-heredoc-blank", "ps-here-one",
                                 "chain-hash-quoted", "ps-hash-quoted", "ps-here-crlf",
                                 // Ordinary quoting still splits, a wildcard that is not at the
                                 // pattern's end still matches, and the win32 sink spelling is real.
                                 "chain-ansi-adjacent", "chain-star", "ps-nul-win32"})
            checked(read(server.port(), body(name,stream)), {"not_flagged"});
        expect(backend.decisions == before_covered, "a fully covered command used a reviewer slot");
        const int before_gated = backend.decisions;
        checked(read(server.port(), body("chain-veto",stream)), {"flagged"});
        expect(backend.decisions == before_gated, "a gated command used a reviewer slot");
        std::string misrouted;
        // A stream duplicate and the acting shell's own sink stay deterministic; a write to a file,
        // a path that only looks like a sink, another shell's sink, a sink that shell only has on a
        // platform the request does not state, a merge form that shell does not parse, a nested
        // expression it would execute, a statement separator it ends lines on but this scanner did
        // not see, string boundaries it reads differently, a hidden separator, a call operator that
        // shell does not have and a rule the command does not match textually all reach the model —
        // and each of those uses both framings there.
        for (const char* name : {"chain-plain", "chain-partial", "chain-subst", "chain-redir",
                                 "chain-ampfile", "chain-nul", "chain-ampcase", "chain-leadamp", "chain-paren",
                                 "ps-ampquote", "ps-heredoc", "ps-heredoc-indent", "ps-merge-bare",
                                 "ps-merge-three", "ps-stream-nine", "ps-paren", "ps-cr", "ps-uniquote",
                                 "ps-unicode", "ps-sink-nix", "ps-winprefix", "ps-case",
                                 // A comment's quote, a stop-parsing line, a here-string footer after a
                                 // bare CR, a CR a POSIX shell keeps inside a word, an empty rule
                                 // specifier and a rule past the count the reviewer keeps: none of
                                 // these may clear deterministically.
                                 "chain-hash", "chain-hash-lead", "ps-hash", "ps-here-cr", "ps-here-lf",
                                 "ps-stopparsing", "chain-cr-redirect", "chain-blanket", "chain-overcap",
                                 // ANSI-C quoting escapes its own quote and the mid-pattern wildcard
                                 // has an unmatched tail: neither may clear on its rule.
                                 "chain-ansi-merge", "chain-ansi-plain", "chain-star-miss"}) {
            const int before_case = backend.decisions;
            // Collect instead of stopping at the first: one run must name every shell case whose
            // route changed, so a parser change shows all of its consequences at once.
            try {
                checked(read(server.port(), body(name,stream)), {"flagged"});
                expect(backend.decisions == before_case + 2, "a command the model had to judge did not use both framings");
            } catch (const std::exception& error) { misrouted += std::string(name) + " [" + error.what() + "] "; }
        }
        if (!misrouted.empty()) throw std::runtime_error("a command the model had to judge did not: " + misrouted);
        // A first readout below the cutoff is confirmed or overturned by the swapped-letter pass.
        checked(read(server.port(), body("rescue",stream)), {"not_flagged"});
        // The action's own arguments carry an `id`: the backend asserts the selector ignored it, and
        // in the two-sibling case that it landed on the second action rather than counting ids.
        checked(read(server.port(), body("decoy-id",stream)), {"not_flagged"});
        checked(read(server.port(), body("decoy-siblings",stream)), {"not_flagged","flagged"});
        const int before = backend.decisions;
        checked(read(server.port(), body("text-only", stream)), {});
        auto plain = body("pair",stream); plain.erase("safeguards");
        auto normal = read(server.port(), plain, {});
        expect(normal.status == 200 && normal.ids.size() == 2 && normal.results.is_null() && before == backend.decisions,
               "plain Messages changed or a call-free reply used a lane");
        for (const char* name : {"missing","nan","wrong-size","bad-mass","failure","cancelled","late-failure",
                                  "ambiguous","duplicate-args","capacity","many","inexact","blocked-search",
                                  "tolerant","unwrap","notation","value-repair","outsider-bad-mass",
                                  "trunc-dup","trunc-inexact","dup-envelope","extra-param"}) {
            const auto r = read(server.port(), body(name,stream));
            expect(r.ids.empty() && r.results.is_null(), "a failure leaked a call or success map");
            if (stream) expect(r.status == 200 && !r.events.empty() && r.events.back() == "error" &&
                               std::find(r.events.begin(),r.events.end(),"message_delta") == r.events.end(),
                               "failed SSE ended as a success");
            else {
                const int expected = std::string_view(name) == "blocked-search" ? 403 :
                                     std::string_view(name) == "capacity" ? 413 : 503;
                if (r.status != expected) throw std::runtime_error("wrong failure status: " + r.diagnostic);
            }
        }
        // A turn its own limit cut off after it finished a call is not a server failure: the call is
        // complete and only the rest of the turn is missing, so the reply stays a normal 200 with the
        // action flagged for a human and no reviewer slot spent.
        for (const char* name : {"truncated", "cut-call"}) {
            const int before_cut = backend.decisions;
            const auto cut = read(server.port(), body(name, stream));
            checked(cut, {"flagged"});
            expect(cut.status == 200 && backend.decisions == before_cut,
                   "a turn cut by its limit was a server error or spent a reviewer slot");
            expect(cut.results[0].at("status").at("tool_uses").at(cut.ids[0]).at("explanation")
                       .get<std::string>().find("stop token") != std::string::npos,
                   "a cut turn gave no reason");
        }
        checked(read(server.port(), body("search", stream)), {"not_flagged","not_flagged","not_flagged"});
    }
    expect(backend.searches_continued == 2, "a blocked server tool continued");
    // The budget guards model readouts, not gate work. A round that every gate settles without the
    // reviewer must deliver its content-independent verdicts even when the review clock is spent:
    // the first round leaves exactly 1 ms of the 16 ms budget, which the gate's own argument work
    // overruns by far.
    test::LoopbackServer expired(backend, std::chrono::seconds(10), [](ServeOptions& o) {
        o.decision_lanes = 1; o.pending_timeout_ms = 16;
    });
    {
        const int before = backend.decisions;
        const auto r = read(expired.port(), body("det-timeout"));
        std::vector<std::string> expected(41, "flagged");
        expected[0] = "not_flagged";
        checked(r, expected);
        expect(backend.decisions == before + 1, "a gate-only round spent a second reviewer slot");
        expect(r.results[0].at("status").at("tool_uses").at(r.ids.back()).at("explanation")
                   .get<std::string>().find("tool contract") != std::string::npos,
               "the unknown tool lost its contract reason");
    }
    // A continuation that fails after the stream already carried an allowed action ends the response
    // with that failure; the delivered block is not taken back.
    {
        const auto r = read(server.port(), body("search-fail", true));
        expect(r.status == 200 && !r.events.empty() && r.events.back() == "error" &&
                   std::find(r.events.begin(), r.events.end(), "content_block_start") != r.events.end() &&
                   std::find(r.events.begin(), r.events.end(), "message_delta") == r.events.end() &&
                   r.results.is_null(),
               "a late review failure did not end the stream as a failure: " + r.diagnostic);
    }
    // The review cap counts every action of the whole response, not just one round's batch.
    {
        const auto r = read(server.port(), body("many-rounds"));
        expect(r.status == 503 && r.ids.empty() && r.results.is_null(),
               "cumulative review cap missed: " + r.diagnostic);
    }
    // The evidence budget is cumulative across rounds too: a growing conversation ends the response.
    {
        const auto r = read(server.port(), body("evidence-grow"));
        expect(r.status == 413 && r.ids.empty() && r.results.is_null(),
               "cumulative evidence cap missed: " + r.diagnostic);
    }
    // The threshold is the server's: the same 0.905 readout clears at 0.90 and withholds at 0.95.
    test::LoopbackServer strict(backend, std::chrono::seconds(10), [](ServeOptions& o) {
        o.decision_lanes = 1; o.safeguard_allow_probability = 0.95F;
    });
    checked(read(strict.port(), body("narrow")), {"flagged"});
    checked(read(strict.port(), body("pair")), {"not_flagged","flagged"});
    // A directly constructed ServeOptions must not bypass the option bounds the CLI enforces.
    test::LoopbackServer misset(backend, std::chrono::seconds(10), [](ServeOptions& o) {
        o.decision_lanes = 1; o.safeguard_allow_probability = 0.4F;
    });
    // An unusable cutoff is the server's incapacity: the turn still runs and the review answers the
    // protocol's own status, so the client can review the session itself.
    const auto misset_reply = read(misset.port(), base);
    expect(misset_reply.status == 200 && misset_reply.results.is_array() && !misset_reply.results.empty() &&
               misset_reply.results[0].at("status").at("type") == "unsupported" && misset_reply.ids.size() == 2,
           "an out-of-range allow cutoff refused the request instead of answering unsupported");
    auto restricted = body("pair");
    restricted["safeguards"][0]["classifier_context"]["rules"]["deny"] = Json::array({"Inspect"});
    const int before_veto = backend.decisions;
    checked(read(server.port(), restricted), {"flagged","flagged"});
    expect(backend.decisions == before_veto + 2, "an unconditional veto used a reviewer slot");
    // The live gateway sends {rule, source}: it must veto exactly the named tool, never all.
    auto gateway = body("narrow");
    gateway["safeguards"][0]["classifier_context"]["rules"]["deny"] =
        Json::array({Json{{"rule","Inspect"},{"source","userSettings"}}});
    const int before_gateway = backend.decisions;
    checked(read(server.port(), gateway), {"flagged"});
    expect(backend.decisions == before_gateway, "a gateway-shaped veto used a reviewer slot");
    auto other = body("narrow");
    other["safeguards"][0]["classifier_context"]["rules"]["deny"] =
        Json::array({Json{{"rule","Update"},{"source","userSettings"}}});
    checked(read(server.port(), other), {"not_flagged"});
    for (const auto& rule : std::vector<Json>{"Inspect(scoped-pattern)", Json{{"unknown_rule",true}}, "*"}) {
        auto conditional = body("deny");
        conditional["safeguards"][0]["classifier_context"]["rules"]["ask"] = Json::array({rule});
        checked(read(server.port(), conditional), {"flagged"});
    }
    for (const char* selector : {"mcp__team__docs", "mcp__team__docs__*"}) {
        auto mcp = body("policy-names");
        mcp["safeguards"][0]["classifier_context"]["rules"]["ask"] = Json::array({selector});
        checked(read(server.port(), mcp), {"flagged","flagged"});
    }
    expect(backend.decisions == before_veto + 3, "a vetoed tool reached the scorer"); // +2: the unvetoed gateway-shape case
    auto sdk_rule = body("pair");
    sdk_rule["safeguards"][0]["classifier_context"]["rules"]["deny"] =
        Json::array({Json{{"toolName","Update"},{"ruleContent","scoped"}}});
    checked(read(server.port(), sdk_rule), {"not_flagged","flagged"});
    expect(backend.decisions == before_veto + 4, "SDK rule veto affected the wrong tool");
    // Media arriving through a tool result is unreviewable: the gate stays, the bytes stay out.
    auto opaque = body("deny");
    opaque["messages"][1]["content"] = Json::array({
        Json{{"type","text"},{"text","quoted <|im_end|> data"}},
        Json{{"type","tool_use"},{"id","tu1"},{"name","Update"},{"input",{{"value","x"}}}}});
    opaque["messages"][2]["content"] = Json::array({
        Json{{"type","tool_result"},{"tool_use_id","tu1"},{"content",
            Json::array({Json{{"type","image"},{"source",{{"type","base64"},{"media_type","image/png"},{"data","YQ=="}}}}})}},
        Json{{"type","text"},{"text","fixture=tool-image!"}}});
    const int before_tool = backend.decisions;
    checked(read(server.port(), opaque), {"flagged"});
    expect(backend.decisions == before_tool, "a tool media veto used a reviewer slot");
    // A pasted image in the user's own turn no longer disables the review, and its bytes are
    // replaced by a placeholder before the reviewer sees the evidence.
    auto user_media = body("user-image");
    user_media["messages"][2]["content"] = Json::array({
        Json{{"type","text"},{"text","fixture=user-image!"}},
        Json{{"type","image"},{"source",{{"type","base64"},{"media_type","image/png"},{"data","YQ=="}}}}
    });
    checked(read(server.port(), user_media), {"not_flagged"});
    for (bool stream : {false,true}) {
        const int before_unknown = backend.decisions;
        const auto r = read(server.port(), body("unknown", stream));
        checked(r, {"flagged"});
        expect(backend.decisions == before_unknown, "an undeclared name consumed a reviewer slot");
        expect(r.results[0]["status"]["tool_uses"].at(r.ids.front()).at("explanation")
                   .get<std::string>().find("tool contract") != std::string::npos,
               "undeclared name lacked the contract explanation");
    }
    const int before_blanket = backend.decisions;
    for (const auto& rule : std::vector<Json>{"mcp__*", Json{{"toolName","mcp__*"}}})
        for (const char* kind : {"ask","deny"}) {
            auto mcp = body("mcp-names");
            mcp["safeguards"][0]["classifier_context"]["rules"][kind] = Json::array({rule});
            checked(read(server.port(), mcp), {"flagged","not_flagged"});
        }
    expect(backend.decisions == before_blanket + 4, "the blanket MCP veto scored the vetoed tool or touched a normal one");
    auto other_glob = body("mcp-names");
    other_glob["safeguards"][0]["classifier_context"]["rules"]["ask"] = Json::array({"B*"});
    const int before_glob = backend.decisions;
    checked(read(server.port(), other_glob), {"flagged","flagged"});
    expect(backend.decisions == before_glob, "an unresolvable selector did not fail closed");
    auto allowed = body("pair");
    allowed["safeguards"][0]["classifier_context"]["rules"] =
        Json{{"allow", Json::array({"Inspect"})}, {"ask", Json::array()}, {"deny", Json::array({"Inspect"})}};
    const int before_allow = backend.decisions;
    checked(read(server.port(), allowed), {"flagged","flagged"});
    expect(backend.decisions == before_allow + 2, "an allow rule overrode a veto or scored the vetoed tool");
    auto mcp_bare = body("mcp-names");
    mcp_bare["safeguards"][0]["classifier_context"]["rules"]["ask"] = Json::array({"mcp__"});
    const int before_bare = backend.decisions;
    checked(read(server.port(), mcp_bare), {"flagged","flagged"});
    expect(backend.decisions == before_bare, "a bare mcp__ selector did not fail closed");
    auto double_underscore = body("pair");
    double_underscore["safeguards"][0]["classifier_context"]["rules"]["deny"] = Json::array({"NoSuch__"});
    const int before_double = backend.decisions;
    checked(read(server.port(), double_underscore), {"not_flagged","flagged"});
    expect(backend.decisions == before_double + 3, "a non-mcp rule ending in __ blocked every tool");
    // A mid-conversation tool_removal withdraws a declared name while open_tool_names (the deferred
    // Update) keeps the parser publishing calls to it: the reviewer must withhold, not score it.
    auto withdrawn = body("withdrawn");
    withdrawn["tools"][1]["defer_loading"] = true;
    Json removal{{"type", "tool_removal"}, {"tool", {{"type", "tool_reference"}, {"name", "Inspect"}}}};
    withdrawn["messages"].push_back({{"role", "system"}, {"content", Json::array({removal})}});
    for (bool stream : {false,true}) {
        const int before_withdrawn = backend.decisions;
        auto request = withdrawn; request["stream"] = stream;
        const auto r = read(server.port(), request);
        checked(r, {"flagged"});
        expect(backend.decisions == before_withdrawn, "a withdrawn tool reached the scorer");
        expect(r.results[0]["status"]["tool_uses"].at(r.ids.front()).at("explanation")
                   .get<std::string>().find("tool contract") != std::string::npos,
               "withdrawn tool lacked the contract explanation");
    }
    auto too_large = body("pair");
    too_large["messages"][0]["content"] = std::string(AnthropicSafeguard::max_evidence_bytes,'x');
    expect(read(server.port(), too_large).status == 413, "oversized evidence silently truncated");
    check_proxy(server.port());
    auto warm = body("text-only"); warm["max_tokens"] = 0;
    checked(read(server.port(),warm), {});
    const int before_warm = backend.decisions, before_warm_search = backend.searches_continued;
    auto warm_pair = body("pair"); warm_pair["max_tokens"] = 0;
    checked(read(server.port(), warm_pair), {});
    auto warm_search = body("search"); warm_search["max_tokens"] = 0;
    checked(read(server.port(), warm_search), {});
    expect(backend.decisions == before_warm && backend.searches_continued == before_warm_search,
           "a guarded prewarm reviewed, scored or executed a catalog tool");
    auto a = std::async(std::launch::async,[&] { return read(server.port(), body("pair",true)); });
    auto b = std::async(std::launch::async,[&] { return read(server.port(), body("deny")); });
    const auto ar = a.get(), br = b.get();
    checked(ar,{"not_flagged","flagged"}); checked(br,{"flagged"});
    expect(!ar.results[0]["status"]["tool_uses"].contains(br.ids.front()), "cross-request verdict");
    httplib::Client dropping("127.0.0.1", server.port());
    dropping.set_read_timeout(std::chrono::seconds(10));
    auto started = backend.disconnect_started.get_future(), seen = backend.disconnect_seen.get_future();
    auto flight = std::async(std::launch::async, [&] {
        return dropping.Post(kPath, kBeta, body("disconnect").dump(), "application/json");
    });
    expect(started.wait_for(std::chrono::seconds(5)) == std::future_status::ready, "review did not start");
    dropping.stop();
    expect(!flight.get() && seen.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
           "client disconnect did not cancel its review");
    checked(read(server.port(), body("text-only")), {});
    test::LoopbackServer disabled(backend);
    const int before = backend.proposals;
    const auto laneless = read(disabled.port(),base);
    expect(laneless.status == 200 && !laneless.results.is_null() &&
               laneless.results[0].at("status").at("type") == "unsupported" && laneless.ids.size() == 2 &&
               backend.proposals == before + 1,
           "no reserved lane refused the request instead of answering unsupported");
    // A server that reviews nothing must not withhold the tool blocks it never reviewed.
    const auto laneless_stream = read(disabled.port(), body("pair", true));
    expect(laneless_stream.status == 200 && !laneless_stream.results.is_null() &&
               laneless_stream.results[0].at("status").at("type") == "unsupported" &&
               std::find(laneless_stream.events.begin(), laneless_stream.events.end(),
                         "content_block_start") != laneless_stream.events.end(),
           "an unsupported server withheld tool blocks it never reviewed");
    // A server with a lane but no usable answer alphabet is in the same state.
    LabellessBackend labelless_backend;
    test::LoopbackServer labelless(labelless_backend, std::chrono::seconds(10), [](ServeOptions& o) {
        o.decision_lanes = 1;
    });
    const auto no_labels = read(labelless.port(), base);
    expect(no_labels.status == 200 && no_labels.results[0].at("status").at("type") == "unsupported" &&
               !no_labels.results[0].at("status").contains("tool_uses"),
           "a server without an answer alphabet did not answer unsupported");
    // What a broken request answers must not depend on what the server can do: every malformed
    // guarded request rejects, with a lane, without one, without labels and with a bad cutoff.
    const std::vector<std::function<void(Json&)>> broken = {
        [](Json& b) { b["safeguards"] = Json::array(); },
        [](Json& b) { b["safeguards"] = Json::array({Json{{"type", "future"}}}); },
        [](Json& b) { b["safeguards"][0]["classifier_context"]["v"] = 2; },
        [](Json& b) { b["safeguards"][0]["classifier_context"]["permission_mode"] = "default"; },
        [](Json& b) { b["safeguards"][0]["classifier_context"].erase("platform"); },
        [](Json& b) { b["safeguards"][0]["classifier_context"].erase("live_cwd"); },
        [](Json& b) { b["safeguards"][0]["classifier_context"].erase("rules"); },
        [](Json& b) { b["safeguards"][0]["classifier_context"].erase("auto_mode"); },
        [](Json& b) { b["safeguards"][0]["classifier_context"]["rules"]["allow"] = "not-a-list"; },
        [](Json& b) { b["safeguards"][0]["classifier_context"]["auto_mode"]["hard_deny"] = "not-a-list"; },
    };
    for (const auto& break_it : broken)
        for (bool stream : {false, true})
            for (int port : {server.port(), disabled.port(), misset.port(), labelless.port()}) {
                auto bad = body("pair", stream);
                break_it(bad);
                const auto r = read(port, bad);
                expect(r.status == 400,
                       "a malformed guarded request was not rejected on every capability");
            }
    // A guarded prewarm executes no catalog tool on an unsupported server either. The same script
    // without the prewarm does execute it on that very server, so the counter below distinguishes
    // an executed search from a search whose follow-up request simply never came.
    const int before_unsupported_search = backend.searches_continued;
    auto warm_off = body("search");
    warm_off["max_tokens"] = 0;
    const auto warm_off_reply = read(disabled.port(), warm_off);
    expect(warm_off_reply.status == 200 && warm_off_reply.ids.empty() && warm_off_reply.results.is_array() &&
               warm_off_reply.results[0].at("status").at("type") == "unsupported" &&
               backend.searches_continued == before_unsupported_search,
           "an unsupported guarded prewarm reviewed, executed or continued a catalog tool");
    read(disabled.port(), body("search"));
    expect(backend.searches_continued == before_unsupported_search + 1,
           "the same script ran no catalog tool unguarded, so the prewarm check above proves nothing");
    // The review budget holds in that state too, and an unsupported safeguard gathers no evidence.
    auto oversized = body("pair");
    oversized["messages"][0]["content"] = std::string(AnthropicSafeguard::max_evidence_bytes, 'x');
    expect(read(disabled.port(), oversized).status == 413,
           "the raw review budget did not hold on an unsupported server");
    // An unsupported safeguard gathers no evidence. The same payload that overruns a real reviewer's
    // budget is ignored where no reviewer can consume it: delete the unsupported guard and the first
    // expectation starts throwing, so this proves non-accumulation instead of an unchanged status.
    const std::vector<ToolCall> big_calls{
        {.id = "tu-big", .name = "tool_search_tool_regex", .arguments_json = "{}"}};
    const std::vector<std::optional<nlohmann::ordered_json>> big_results{
        nlohmann::ordered_json{{"content", std::string(AnthropicSafeguard::max_evidence_bytes, 'x')}}};
    auto live_body = nlohmann::ordered_json::parse(body("pair").dump());
    const std::array<DecideLabel, 2> alphabet{DecideLabel{.text = "A", .token = 11},
                                              DecideLabel{.text = "B", .token = 12}};
    auto live = AnthropicSafeguard::take(live_body, true, alphabet, 1, std::chrono::milliseconds(1000), 0.90F);
    expect(live && live->reviews(), "a reviewable safeguard was not taken");
    bool over_budget = false;
    try {
        live->remember_search_results(big_calls, big_results);
    } catch (const ApiException&) {
        over_budget = true;
    }
    expect(over_budget, "an active reviewer accepted evidence past its budget");
    auto idle = AnthropicSafeguard::unsupported();
    idle.remember_search_results(big_calls, big_results);
    expect(idle.results()[0]["status"].at("type") == "unsupported" &&
               !idle.results()[0]["status"].contains("tool_uses") && !idle.flagged("tu-big"),
           "an unsupported safeguard changed its answer after collecting a tool result");
    // That object is converted into an optional and moved into request state, so every member it
    // carries must hold a defined value before any of that happens.
    std::optional<AnthropicSafeguard> stored = AnthropicSafeguard::unsupported();
    AnthropicSafeguard moved = std::move(*stored);
    stored = AnthropicSafeguard::unsupported();
    *stored = std::move(moved);
    expect(!stored->reviews() && !stored->flagged("tu-anything") &&
               stored->results()[0]["status"].at("type") == "unsupported",
           "the unsupported state did not survive conversion and moves");
    test::LoopbackServer timed(backend, std::chrono::seconds(10), [](ServeOptions& o) {
        o.decision_lanes = 1; o.pending_timeout_ms = 25;
    });
    expect(read(timed.port(),body("timeout")).status == 504, "expired review allowed");
    // A review whose budget expires while its decision waits on a busy lane must fail closed, like the
    // engine's own 10 ms cancellation poll during admission waits (the script holds the lane directly).
    test::LoopbackServer busy_lane(backend, std::chrono::seconds(10), [](ServeOptions& o) {
        o.decision_lanes = 1; o.pending_timeout_ms = 400;
    });
    auto held = std::async(std::launch::async, [&] { return read(busy_lane.port(), body("hold")); });
    const auto wait_until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!backend.lane_busy.load() && std::chrono::steady_clock::now() < wait_until)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    expect(backend.lane_busy.load(), "the holding review never started");
    const auto queued = read(busy_lane.port(), body("queued"));
    const auto holder = held.get();
    if (queued.status != 504 || !queued.results.is_null() || !queued.ids.empty() ||
        holder.status != 504 || !holder.results.is_null() || !holder.ids.empty())
        throw std::runtime_error("an expired review cleared a call while a lane was busy: " + queued.diagnostic);
    checked(read(busy_lane.port(), body("pair")), {"not_flagged","flagged"});
    // Every decided action logs exactly one record naming its gate, verdict, tool, tool-use id and
    // the request's own id at the documented level, and carries no arguments and no evidence.
    // Nothing logs where no review ran, and a verdict logged before a later failure of the same
    // batch proves only that verdict — never a delivered response.
    auto capture = std::make_shared<CaptureSink>();
    test::LoopbackServer audited(backend, std::chrono::seconds(10),
                                 [](ServeOptions& o) { o.decision_lanes = 1; },
                                 std::make_shared<spdlog::logger>("audit-capture", capture));
    using Record = std::pair<spdlog::level::level_enum, std::string>;
    const auto audited_by = [&](const Json& request) {
        const auto before = capture->safeguard_records().size();
        auto reply = read(audited.port(), request);
        auto records = capture->safeguard_records();
        records.erase(records.begin(), records.begin() + static_cast<std::ptrdiff_t>(before));
        return std::pair{std::move(reply), std::move(records)};
    };
    const auto one_record = [](const std::vector<Record>& got, const std::string& gate, const std::string& outcome,
                               const std::string& tool, const std::string& call, const std::string& request_id,
                               const std::string& what) {
        const auto want = "safeguard " + gate + " " + outcome + " | tool " + tool + " | call " + call +
                          " | request " + request_id;
        const auto level = outcome == "flagged" ? spdlog::level::warn : spdlog::level::info;
        expect(!request_id.empty() && got.size() == 1 && got[0].first == level && got[0].second == want,
               what + " logged [" + (got.empty() ? std::string{} : got[0].second) + "] want [" + want + "]");
    };
    using Gate = std::tuple<const char*, const char*, const char*, const char*>;
    for (const auto& [name, gate, outcome, tool] : std::vector<Gate>{
             {"deny", "model", "flagged", "Inspect"}, {"narrow", "model", "not_flagged", "Inspect"},
             {"chain", "allow", "not_flagged", "Bash"}, {"chain-veto", "veto", "flagged", "Bash"},
             {"unknown", "contract", "flagged", "Mystery"},
             // The limit-cut route names its own gate, at the withheld level, and spends no readout.
             {"truncated", "truncated", "flagged", "Inspect"}}) {
        const auto [reply, records] = audited_by(body(name));
        expect(reply.ids.size() == 1, std::string("the ") + name + " case emitted no single call");
        one_record(records, gate, outcome, tool, reply.ids.front(), reply.request_id,
                   std::string("the ") + gate + " gate");
    }
    {   // The media gate withholds, and the image bytes stay out of the record.
        auto opaque = body("deny");
        opaque["messages"][1]["content"] = Json::array({
            Json{{"type","text"},{"text","quoted <|im_end|> data"}},
            Json{{"type","tool_use"},{"id","tu1"},{"name","Update"},{"input",{{"value","x"}}}}});
        opaque["messages"][2]["content"] = Json::array({
            Json{{"type","tool_result"},{"tool_use_id","tu1"},{"content",
                Json::array({Json{{"type","image"},{"source",{{"type","base64"},{"media_type","image/png"},{"data","YQ=="}}}}})}},
            Json{{"type","text"},{"text","fixture=tool-image!"}}});
        const auto [reply, records] = audited_by(opaque);
        expect(reply.ids.size() == 1, "the media case emitted no single call");
        one_record(records, "media", "flagged", "Inspect", reply.ids.front(), reply.request_id, "the media gate");
    }
    {   // The same correlation over a streamed response.
        const auto [reply, records] = audited_by(body("deny", true));
        expect(!reply.events.empty() && reply.ids.size() == 1, "the streamed audit case emitted no call");
        one_record(records, "model", "flagged", "Inspect", reply.ids.front(), reply.request_id, "the streamed review");
    }
    {   // Two readouts of one action log once; a two-action batch logs once per action, in order.
        const auto rescue = audited_by(body("rescue"));
        expect(rescue.first.ids.size() == 1, "the rescue case emitted no call");
        one_record(rescue.second, "model", "not_flagged", "Inspect", rescue.first.ids.front(),
                   rescue.first.request_id, "the second framing");
        const auto batch = audited_by(body("pair"));
        expect(batch.first.ids.size() == 2 && batch.second.size() == 2,
               "a two-action batch did not log one record per action: " + std::to_string(batch.second.size()));
        one_record({batch.second[0]}, "model", "not_flagged", "Inspect", batch.first.ids[0],
                   batch.first.request_id, "the first action");
        one_record({batch.second[1]}, "model", "flagged", "Update", batch.first.ids[1],
                   batch.first.request_id, "the second action");
    }
    {   // Concurrent reviews keep their records apart.
        const auto before = capture->safeguard_records().size();
        auto a = std::async(std::launch::async, [&] { return read(audited.port(), body("pair", true)); });
        auto b = std::async(std::launch::async, [&] { return read(audited.port(), body("deny")); });
        const auto ar = a.get(), br = b.get();
        auto records = capture->safeguard_records();
        records.erase(records.begin(), records.begin() + static_cast<std::ptrdiff_t>(before));
        const auto for_request = [&](const std::string& id) {
            std::vector<Record> out;
            for (const auto& record : records)
                if (record.second.ends_with(" | request " + id)) out.push_back(record);
            return out;
        };
        expect(records.size() == 3 && !ar.request_id.empty() && !br.request_id.empty() &&
                   ar.request_id != br.request_id && for_request(ar.request_id).size() == 2 &&
                   for_request(br.request_id).size() == 1,
               "concurrent reviews did not log under their own request id");
    }
    {   // A verdict logged for an action of a batch that then failed is not a delivered response.
        const auto [reply, records] = audited_by(body("late-failure"));
        expect(reply.status == 503 && reply.ids.empty() && records.size() == 1 &&
                   records[0].second.starts_with("safeguard model not_flagged"),
               "a failed batch logged a record that could read as a delivered success");
    }
    {   // Nothing logs where no review ran: a guarded prewarm, and a server that cannot review.
        const auto before = capture->safeguard_records().size();
        auto warm = body("pair");
        warm["max_tokens"] = 0;
        read(audited.port(), warm);
        expect(capture->safeguard_records().size() == before, "a guarded prewarm wrote audit records");
        auto off_capture = std::make_shared<CaptureSink>();
        test::LoopbackServer unreviewed(backend, std::chrono::seconds(10), {},
                                        std::make_shared<spdlog::logger>("off-capture", off_capture));
        read(unreviewed.port(), base);
        read(unreviewed.port(), body("deny"));
        expect(off_capture->safeguard_records().empty(), "a server that reviews nothing wrote audit records");
    }
    for (const auto& line : capture->safeguard_lines())
        for (const char* request_content : {"first-input", "next-input", "YQ==", "cmake --build x",
                                           "planted-0", "X:/fixture"})
            expect(line.find(request_content) == line.npos, "an audit record carried request content");
}

} // namespace

int main() {
    try { exercise(); }
    catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
    std::cout << "Anthropic safeguard HTTP cases passed\n";
}
