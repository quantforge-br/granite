// src/models/hy_v4_flash/pretok_test.cpp - the hy_v4 pre-tokenizer on strings whose pieces the expressions fix: the ends are
// those Hugging Face's tokenizers gives with the release's tokenizer.json.
#include "models/hy_v4_flash/pretok.hpp"

#include <cstdio>
#include <string>

int main() {
    struct Case {
        const char* text;
        std::vector<size_t> ends;
    };
    const Case cases[] = {
        {"Hello world", {5, 11}},
        {"x = 12345", {1, 3, 4, 7, 9}},
        {"a.b", {1, 3}},
        {"end.\012\012Next", {3, 6, 10}},
        {"two  spaces", {3, 4, 11}},
        {"\344\275\240\345\245\275 world", {6, 12}},
        {"\344\275\240\345\245\275\357\274\214\344\270\226\347\225\214\357\274\201\343\202\253\343\202\277\343\202\253\343\203\212", {6, 9, 15, 18, 30}},
        {"for (int i=0; i<10; ++i) { a[i] += 3.14; }\012\012\011return x_y;", {3, 5, 8, 10, 11, 12, 13, 15, 16, 18, 19, 22, 23, 24, 26, 28, 30, 31, 34, 35, 36, 37, 39, 40, 44, 51, 53, 55, 56}},
        {"N\303\243o \303\251 s\303\263 isso: a\303\247\303\243o, cora\303\247\303\243o.", {4, 7, 11, 16, 17, 24, 25, 35, 36}},
        {"  leading\012\012  trailing  ", {1, 9, 11, 12, 21, 23}},
        {" \342\200\213 x", {1, 4, 6}},
        {"e\314\201a \314\201b", {4, 8}},
        {"\015\012\015\012 a", {4, 6}},
        {"1\331\242\331\24345", {5, 7}},
        {"\001\002ab", {1, 4}},
        {"!! \077\012.", {2, 5, 6}},
        {"\302\240x\343\200\200 y", {3, 6, 8}},
        {"\360\237\230\200\360\237\207\247\360\237\207\267 ok", {12, 15}},
        {"a\342\200\250b", {1, 5}},
        {"", {}},
    };
    int failures = 0;
    for (const Case& c : cases) {
        std::vector<size_t> ends;
        granite::models::hy_v4_flash::pretok(c.text, std::string(c.text).size(), ends);
        if (ends == c.ends) continue;
        ++failures;
        std::printf("FAIL \"%s\":", c.text);
        for (const size_t e : ends) std::printf(" %zu", e);
        std::printf("\n");
    }
    std::printf("hy_v4_flash_pretok_test: %d failures\n", failures);
    return failures != 0;
}
