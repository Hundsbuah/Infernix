#pragma once

#include "serve/decide.h"

#include <array>
#include <chrono>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::serve {

class GenerationBackend;
struct GenerationOutcome;

// The request's `rules.allow` list, bounded in count. Every rule it keeps is matched against every
// subcommand of every gated call, so the list is the one input whose cost the request scales freely
// with: the body bound bounds the text, never this product. A list past the cap is not a reviewer
// budget, and rules beyond it are absent exactly as one the parser cannot read is — they grant
// nothing, and those calls take the model path.
inline constexpr std::size_t kMaximumAllowRules = 256;

// Per Messages response, owned by its HTTP handler or its streaming provider.
class AnthropicSafeguard {
public:
    static constexpr std::string_view beta = "dangerous-tool-use-2026-09-03";
    static constexpr std::size_t max_evidence_bytes = 4U * 1024U * 1024U;

    // Recognize a comma-separated header value. Reject an unknown revision of this capability.
    static bool has_beta(std::string_view value);
    // Takes evidence from the original body after the ordinary Messages parser consumed it.
    // `allow_probability` is the absolute probability a model check must reach on its allow side
    // to clear an action (the parsed option range 0.5..0.99, re-checked here); a first readout
    // that blocks is re-tested by a second readout with the answer letters swapped, and either
    // clearing clears the action. Vetoes, the tool-contract gate and failure paths ignore the
    // threshold and never reach a readout. A shell command whose every subcommand is covered by
    // the request's own allow rules clears deterministically without a readout (serving.md). A
    // server that cannot run the check at all (no decision lane, no usable A/B labels, an
    // out-of-range cutoff) answers `unsupported` instead of failing the request: this server then
    // reviews nothing, and whether the client reviews the session itself depends on its version and
    // configuration. Malformed input still rejects.
    // One record per decided action: which gate decided it and what the verdict was. Redacted by
    // construction — no evidence, arguments or model output ever reaches it.
    using Audit = std::function<void(std::string_view tool_use_id, std::string_view tool,
                                     std::string_view path, std::string_view outcome)>;
    static std::optional<AnthropicSafeguard> take(RequestJson& body, bool paired_beta,
                                                  std::span<const DecideLabel> labels, unsigned lanes,
                                                  std::chrono::milliseconds budget, float allow_probability,
                                                  Audit audit = {});
    // The same `unsupported` answer, for a caller that established the incapacity itself.
    [[nodiscard]] static AnthropicSafeguard unsupported();

    // Review the full batch before any server tool runs. Model checks use synchronous readouts
    // from the loaded model and have a shared per-response deadline. `contract` is every tool
    // name with a definition the conversation still stands by (declared, deferred or added, not
    // withdrawn); a call naming anything else is never auto-approved.
    void review(GenerationBackend& service, const GenerationOutcome& outcome, std::span<const ToolCall> calls,
                std::span<const std::string> contract, const std::function<bool()>& cancelled);
    [[nodiscard]] bool flagged(const std::string& id) const;
    void remember_search_results(std::span<const ToolCall> calls,
                                 std::span<const std::optional<RequestJson>> results);
    [[nodiscard]] const RequestJson& results() const noexcept { return results_; }
    // False when the server cannot review: the response carries the `unsupported` status, nothing
    // is reviewed, vetoed or withheld, and tool blocks stream as on an ordinary route.
    [[nodiscard]] bool reviews() const noexcept { return reviews_; }

private:
    using Readout = std::function<infernix::PromptReadout(const GenerationRequest&)>;
    AnthropicSafeguard() = default;
    AnthropicSafeguard(std::string evidence, std::span<const DecideLabel> labels, std::chrono::milliseconds budget,
                      std::set<std::string> restricted_tools, std::vector<std::pair<std::string, std::string>> allow_rules,
                      std::string platform, bool opaque_media, float allow_probability, Audit audit);
    // Reviews one batch; true when any action reached a model readout.
    bool evaluate(std::span<const ToolCall> calls, std::string_view assistant_text,
                  std::span<const std::string> contract, const Readout& readout);
    // Every member needs an initializer: the unsupported guard is default-constructed and then
    // moved into its optional, and a move reads each scalar member.
    std::array<DecideLabel, 2> labels_{};
    std::chrono::steady_clock::duration remaining_{};
    std::set<std::string> restricted_tools_;
    // Parsed `rules.allow` entries as (tool pattern, command pattern) in the client's wildcard
    // syntax; an entry the parser cannot read exactly is absent, so it never grants anything.
    std::vector<std::pair<std::string, std::string>> allow_rules_;
    // The request's own `classifier_context.platform`, kept because shell semantics differ by
    // operating system: a deterministic verdict may only use a form this environment runs.
    std::string platform_;
    bool opaque_media_ = false;
    bool reviews_ = true;
    float allow_probability_ = 0.90F;
    std::string evidence_;
    RequestJson results_;
    Audit audit_;
};

} // namespace infernix::serve
