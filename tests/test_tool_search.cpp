// Server-side tool search over deferred declarations: the Python-re subset the regex variant
// accepts (case-insensitive re.search per field, linear-time matching), the constructs it refuses,
// and BM25 ranking. The expected matches follow Python's re module for the same pattern and text.
// The text budgets of both sides (pattern, query, declaration fields) and how each refusal is
// reported are checked here too.

#include "serve/tool_search.h"

#include <cstddef>
#include <functional>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace infernix::serve;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

// Strict UTF-8, as the JSON serializer's strict handler reads it: every text this layer hands on has
// to be valid UTF-8, a search refusal's message included.
bool valid_utf8(std::string_view text) {
    for (std::size_t index = 0; index < text.size();) {
        const unsigned char lead = static_cast<unsigned char>(text[index]);
        std::size_t length       = 0;
        unsigned char low = 0x80, high = 0xBF;
        if (lead < 0x80U) {
            length = 1;
        } else if (lead >= 0xC2U && lead <= 0xDFU) {
            length = 2;
        } else if (lead >= 0xE0U && lead <= 0xEFU) {
            length = 3;
            if (lead == 0xE0U) { low = 0xA0U; } else if (lead == 0xEDU) { high = 0x9FU; }
        } else if (lead >= 0xF0U && lead <= 0xF4U) {
            length = 4;
            if (lead == 0xF0U) { low = 0x90U; } else if (lead == 0xF4U) { high = 0x8FU; }
        } else {
            return false;
        }
        if (index + length > text.size()) { return false; }
        for (std::size_t step = 1; step < length; ++step) {
            const unsigned char byte = static_cast<unsigned char>(text[index + step]);
            if (byte < low || byte > high) { return false; }
            low  = 0x80;
            high = 0xBF;
        }
        index += length;
    }
    return true;
}

ToolDefinition tool(std::string name, std::string description, std::string schema) {
    ToolDefinition definition;
    definition.name              = std::move(name);
    definition.description       = std::move(description);
    definition.input_schema_json = std::move(schema);
    definition.deferred          = true;
    return definition;
}

std::vector<ToolDefinition> catalog() {
    return {
        tool("get_weather", "Get the current weather at a location",
             R"({"type":"object","properties":{"location":{"type":"string","description":"City and country"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}}})"),
        tool("search_files", "Search through files in the workspace",
             R"({"type":"object","properties":{"query":{"type":"string"},"file_types":{"type":"array","items":{"type":"string"},"description":"Extensions such as .cpp"}}})"),
        tool("get_user_data", "Read a user's profile",
             R"({"type":"object","properties":{"user_id":{"type":"string"}}})"),
        tool("slackPostMessage", "Post a message to a Slack channel; supports forecasts in "
                                 "threads",
             R"({"type":"object","properties":{"channel":{"type":"string"},"text":{"type":"string"}}})"),
        tool("database_query", "Run a read-only SQL query against the analytics database",
             R"({"type":"object","properties":{"sql":{"type":"string"}}})"),
    };
}

std::vector<std::size_t> regex(const ToolSearchIndex& index, const std::string& pattern,
                               std::size_t limit = 10) {
    return index.regex(pattern, limit);
}

std::string input_error(const std::function<void()>& action) {
    try {
        action();
    } catch (const ToolSearchInputError& error) { return error.what(); } catch (...) {
        return "wrong exception";
    }
    return {};
}

int test_regex_matching() {
    const std::vector<ToolDefinition> tools = catalog();
    const ToolSearchIndex index(tools);
    int failures = 0;
    failures += check(regex(index, "weather") == std::vector<std::size_t>{0},
                      "a literal did not match the name");
    failures += check(regex(index, "WEATHER") == std::vector<std::size_t>{0},
                      "matching was not case-insensitive");
    failures += check(regex(index, "get_.*_data") == std::vector<std::size_t>{2},
                      "a wildcard name pattern did not match");
    // Name matches come first, then description and argument matches, each in declaration order.
    failures += check(regex(index, "forecast|weather") == std::vector<std::size_t>{0, 3},
                      "alternation over names and descriptions ranked wrongly");
    failures += check(regex(index, "database.*query|query.*database") ==
                          std::vector<std::size_t>{4},
                      "either-order alternation did not match");
    failures += check(regex(index, "city and country") == std::vector<std::size_t>{0},
                      "an argument description was not searched");
    failures += check(regex(index, "^file_types$") == std::vector<std::size_t>{1},
                      "an argument name was not searched as its own field");
    failures += check(regex(index, "^get_") == std::vector<std::size_t>{0, 2},
                      "^ did not anchor at a field start");
    failures += check(regex(index, "data$") == std::vector<std::size_t>{2},
                      "$ did not anchor at a field end");
    // "slackPostMessage": no boundary between "slack" and "Post".
    failures += check(regex(index, R"(^slack\b)").empty() &&
                          regex(index, R"(^slack\B)") == std::vector<std::size_t>{3},
                      "word boundaries do not follow Python's \\b");
    failures += check(regex(index, "[A-Z]{4}POST") == std::vector<std::size_t>{3},
                      "a class with a counted repeat did not fold case");
    failures += check(regex(index, R"(sql\b)") == std::vector<std::size_t>{4},
                      "an escape sequence did not match");
    failures += check(regex(index, R"(\.cpp)") == std::vector<std::size_t>{1},
                      "an escaped dot did not match a literal dot");
    failures += check(regex(index, "(?:user)_(id|data)") == std::vector<std::size_t>{2},
                      "groups did not match");
    failures += check(regex(index, "(?-i:WEATHER)").empty() &&
                          regex(index, "(?-i:weather)") == std::vector<std::size_t>{0},
                      "a scoped flag did not switch case sensitivity");
    failures += check(regex(index, "nothing_matches_this").empty(), "a non-match matched");
    failures += check(regex(index, "", 2) == std::vector<std::size_t>{0, 1},
                      "an empty pattern did not match every tool up to the limit");
    failures += check(regex(index, "e", 3).size() == 3, "the limit was not applied");
    return failures;
}

int test_regex_refusals() {
    const std::vector<ToolDefinition> tools = catalog();
    const ToolSearchIndex index(tools);
    int failures = 0;
    for (const std::string pattern :
         {"(?=weather)", "(?!x)y", "(?<=get_)weather", "(a)\\1", "(?P<n>a)(?P=n)", "a*+",
          "(?>a)", "(?(1)a|b)"}) {
        failures += check(input_error([&] { (void)regex(index, pattern); })
                                  .find("Unsupported regular expression pattern") == 0,
                          "a backtracking-only construct was accepted: " + pattern);
    }
    for (const std::string pattern : {"(", "weather)", "[a-", "*a", "a**", "[z-a]", R"(\q)",
                                      "a{3,1}", "a(?i)b"}) {
        failures += check(input_error([&] { (void)regex(index, pattern); })
                                  .find("Invalid regular expression pattern") == 0,
                          "a malformed pattern was accepted: " + pattern);
    }
    // An escape past the last code point is refused before it can overflow (it used to wrap into a class
    // range that matched nearly everything); a comment is no item; an empty group repeats as Python's does.
    for (const std::string pattern : {R"([\UFFFFFFFF-A])", R"(\U80000000)", R"(\U00110000)", "(?#x)*a", "(?#open"}) {
        failures += check(input_error([&] { (void)regex(index, pattern); })
                                  .find("Invalid regular expression pattern") == 0,
                          "a pattern Python refuses was accepted: " + pattern);
    }
    failures += check(regex(index, "(?:){5}weather") == std::vector<std::size_t>{0} &&
                          regex(index, "()*weather") == std::vector<std::size_t>{0} &&
                          regex(index, "weathe(?#x)*r") == std::vector<std::size_t>{0},
                      "an empty group's repeat or a comment before a quantifier is not read as Python reads it");
    failures += check(input_error([&] { (void)regex(index, "missing) at"); }) ==
                          "Invalid regular expression pattern: unbalanced parenthesis at position 7",
                      "the error position is not Python's");
    failures += check(!input_error([&] { (void)regex(index, std::string(201, 'a')); }).empty() &&
                          input_error([&] { (void)regex(index, std::string(200, 'a')); }).empty(),
                      "the 200-character pattern limit is wrong");
    failures += check(!input_error([&] { (void)regex(index, "(?:(?:a{100}){100}){100}"); }).empty(),
                      "an expansion past the state limit compiled");
    failures += check(!input_error([&] { (void)regex(index, "(?:(?:a{0}){10000}){10000}"); }).empty(),
                      "an empty repetition storm compiled without a bound");
    failures += check(input_error([&] { (void)regex(index, std::string(201, 'a')); })
                          .find("201 characters") != std::string::npos,
                      "the pattern-length refusal no longer names the pattern's length");
    // The cap counts code points: 150 three-byte characters are 450 bytes and still fit.
    std::string wide;
    for (int count = 0; count < 150; ++count) { wide += "\xE2\x82\xAC"; }
    failures += check(input_error([&] { (void)regex(index, wide); }).empty(),
                      "a pattern inside the code-point cap was refused for its byte length");
    // A refused extension group names its code point whole: the message is text the response carries,
    // and a lone trail byte fails the serializer instead of answering the search.
    const std::string extension = input_error([&] { (void)regex(index, "(?\xE2\x82\xAC"); });
    failures += check(extension.find("unknown extension ?\xE2\x82\xAC") != std::string::npos &&
                          valid_utf8(extension),
                      "a refused extension group truncated its code point");
    const std::string sentinel = input_error([&] { (void)regex(index, "(?"); });
    failures += check(!sentinel.empty() && valid_utf8(sentinel),
                      "the end-of-pattern sentinel reached the extension-group refusal");
    return failures;
}

int test_bm25() {
    const std::vector<ToolDefinition> tools = catalog();
    const ToolSearchIndex index(tools);
    int failures = 0;
    const std::vector<std::size_t> weather = index.bm25("what is the weather forecast", 5);
    failures += check(!weather.empty() && weather.front() == 0,
                      "BM25 did not rank the weather tool first");
    failures += check(index.bm25("post slack messages", 5).front() == 3,
                      "BM25 did not split camelCase names or fold plurals");
    failures += check(index.bm25("SQL database", 1) == std::vector<std::size_t>{4},
                      "BM25 did not rank by term weight or apply the limit");
    failures += check(index.bm25("xylophone", 5).empty(), "BM25 returned unrelated tools");
    failures += check(!input_error([&] { (void)index.bm25("!!!", 5); }).empty(),
                      "a query without words was accepted");
    failures += check(!input_error([&] { (void)index.bm25(std::string(501, 'a'), 5); }).empty(),
                      "the 500-character query limit was not applied");
    return failures;
}

// The declaration side of the budget: what one tool may contribute, what the whole search may
// contribute, and how text that does not decode is refused.
int test_declaration_text() {
    int failures = 0;
    const std::string at_cap(kToolSearchMaximumFieldBytes, 'x');
    failures += check(input_error([&] {
                          const std::vector<ToolDefinition> tools{tool("get_weather", at_cap, "{}")};
                          const ToolSearchIndex index(tools);
                          (void)index;
                      }).empty(),
                      "a searched field at the byte budget was refused");
    failures += check(!input_error([&] {
                          const std::vector<ToolDefinition> tools{
                              tool("get_weather", at_cap + "x", "{}")};
                          const ToolSearchIndex index(tools);
                          (void)index;
                      }).empty(),
                      "a searched field over the byte budget was indexed");
    // Fields at the per-field cap may not add up past what one search indexes.
    failures += check(!input_error([&] {
                          std::vector<ToolDefinition> tools;
                          for (std::size_t count = 0;
                               count <= kToolSearchMaximumTextBytes / kToolSearchMaximumFieldBytes;
                               ++count) {
                              tools.push_back(tool("t" + std::to_string(count), at_cap, "{}"));
                          }
                          const ToolSearchIndex index(tools);
                          (void)index;
                      }).empty(),
                      "the searched-text budget was not applied");
    // Text that does not decode is refused the way a pattern or a query is: a plain
    // std::invalid_argument from the decoder would leave the search route as a 500.
    const std::string message = input_error([&] {
        const std::vector<ToolDefinition> tools{tool("get_weather", "broken \xFF byte", "{}")};
        const ToolSearchIndex index(tools);
        (void)index;
    });
    failures += check(!message.empty() && message != "wrong exception",
                      "undecodable declaration text was not refused as tool search input");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_regex_matching();
    failures += test_regex_refusals();
    failures += test_bm25();
    failures += test_declaration_text();
    if (failures != 0) {
        std::cerr << failures << " tool search check(s) failed\n";
        return 1;
    }
    std::cout << "tool search tests passed\n";
    return 0;
}
