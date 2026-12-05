#if !defined(__STDC_VERSION__) || __STDC_VERSION__ < 202311L
#error "Strict ISO C23 (-std=c23) is required"
#endif

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static constexpr size_t E2E_MAX_FILE_BYTES = 64u * 1024u * 1024u;
static constexpr size_t E2E_KEY_CAP = 128u;
static constexpr size_t E2E_STR_CAP = 128u;
static constexpr size_t E2E_MAX_CSV_COLS = 64u;
static constexpr size_t E2E_MAX_RULES = 128u;

typedef enum E2eValueKind : uint8_t {
    E2E_VAL_NUMERIC = 0u,
    E2E_VAL_NONFINITE = 1u,
    E2E_VAL_STRING = 2u,
} E2eValueKind;

typedef struct E2eMetric {
    char         key[E2E_KEY_CAP];
    E2eValueKind kind;
    double       num;
    char         str[E2E_STR_CAP];
    double      *series;
    size_t       series_len;
    size_t       series_cap;
    size_t       nonfinite_in_series;
} E2eMetric;

typedef struct E2eMetricTable {
    E2eMetric *items;
    size_t     count;
    size_t     cap;
    size_t     numeric_count;
    size_t     nonfinite_count;
} E2eMetricTable;

static int ascii_strcasecmp(const char *a, const char *b) {
    for (;;) {
        unsigned char ca = (unsigned char)tolower((unsigned char)*a);
        unsigned char cb = (unsigned char)tolower((unsigned char)*b);
        if (ca != cb) {
            return (int)ca - (int)cb;
        }
        if (ca == '\0') {
            return 0;
        }
        a++;
        b++;
    }
}

static int ascii_strncasecmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        unsigned char ca = (unsigned char)tolower((unsigned char)a[i]);
        unsigned char cb = (unsigned char)tolower((unsigned char)b[i]);
        if (ca != cb) {
            return (int)ca - (int)cb;
        }
        if (ca == '\0') {
            return 0;
        }
    }
    return 0;
}

static const char *find_ci_substr(const char *haystack, size_t hay_len, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0u) {
        return haystack;
    }
    if (hay_len < nlen) {
        return nullptr;
    }
    for (size_t i = 0u; i <= hay_len - nlen; i++) {
        if (ascii_strncasecmp(haystack + i, needle, nlen) == 0) {
            return haystack + i;
        }
    }
    return nullptr;
}

static void copy_bounded(char *dst, size_t dst_cap, const char *src, size_t src_len) {
    if (dst_cap == 0u) {
        return;
    }
    size_t n = src_len < (dst_cap - 1u) ? src_len : (dst_cap - 1u);
    if (n > 0u) {
        memcpy(dst, src, n);
    }
    dst[n] = '\0';
}

static bool is_ident_start(char c) {
    unsigned char uc = (unsigned char)c;
    return isalpha(uc) != 0 || c == '_';
}

static bool is_ident_char(char c) {
    unsigned char uc = (unsigned char)c;
    return isalnum(uc) != 0 || c == '_' || c == '.' || c == '-';
}

static bool is_nonfinite_token(const char *tok) {
    if (tok == nullptr || tok[0] == '\0') {
        return false;
    }
    const char *p = tok;
    if (*p == '+' || *p == '-') {
        p++;
    }
    if (ascii_strcasecmp(p, "nan") == 0 ||
        ascii_strcasecmp(p, "inf") == 0 ||
        ascii_strcasecmp(p, "infinity") == 0) {
        return true;
    }
    if (ascii_strncasecmp(p, "nan(", 4u) == 0) {
        return true;
    }
    return false;
}

static void trim_span(const char *s, size_t len, size_t *out_start, size_t *out_len) {
    size_t a = 0u;
    size_t b = len;
    while (a < b && isspace((unsigned char)s[a]) != 0) {
        a++;
    }
    while (b > a && isspace((unsigned char)s[b - 1u]) != 0) {
        b--;
    }
    *out_start = a;
    *out_len = b - a;
}

static void e2e_table_init(E2eMetricTable *t) {
    memset(t, 0, sizeof(*t));
}

static void e2e_table_free(E2eMetricTable *t) {
    if (t == nullptr) {
        return;
    }
    for (size_t i = 0u; i < t->count; i++) {
        free(t->items[i].series);
    }
    free(t->items);
    memset(t, 0, sizeof(*t));
}

static E2eMetric *e2e_table_find_mut(E2eMetricTable *t, const char *key) {
    for (size_t i = 0u; i < t->count; i++) {
        if (strcmp(t->items[i].key, key) == 0) {
            return &t->items[i];
        }
    }
    return nullptr;
}

static const E2eMetric *e2e_table_find(const E2eMetricTable *t, const char *key) {
    for (size_t i = 0u; i < t->count; i++) {
        if (strcmp(t->items[i].key, key) == 0) {
            return &t->items[i];
        }
    }
    return nullptr;
}

static E2eMetric *e2e_table_get_or_add(E2eMetricTable *t, const char *key) {
    E2eMetric *existing = e2e_table_find_mut(t, key);
    if (existing != nullptr) {
        return existing;
    }
    if (t->count == t->cap) {
        size_t new_cap = t->cap == 0u ? 32u : t->cap * 2u;
        E2eMetric *grown = (E2eMetric *)realloc(t->items, new_cap * sizeof(E2eMetric));
        if (grown == nullptr) {
            return nullptr;
        }
        t->items = grown;
        t->cap = new_cap;
    }
    E2eMetric *slot = &t->items[t->count++];
    memset(slot, 0, sizeof(*slot));
    copy_bounded(slot->key, sizeof(slot->key), key, strlen(key));
    slot->kind = E2E_VAL_STRING;
    return slot;
}

static bool metric_push_series(E2eMetric *m, double val) {
    if (m->series_len == m->series_cap) {
        size_t new_cap = m->series_cap == 0u ? 16u : m->series_cap * 2u;
        double *grown = (double *)realloc(m->series, new_cap * sizeof(double));
        if (grown == nullptr) {
            return false;
        }
        m->series = grown;
        m->series_cap = new_cap;
    }
    m->series[m->series_len++] = val;
    return true;
}

static void record_parsed_value(E2eMetricTable *t,
                                const char *key,
                                E2eValueKind kind,
                                double num,
                                const char *raw_str,
                                bool push_to_series) {
    if (key == nullptr || key[0] == '\0') {
        return;
    }
    E2eMetric *m = e2e_table_get_or_add(t, key);
    if (m == nullptr) {
        return;
    }
    if (kind == E2E_VAL_NONFINITE || (kind == E2E_VAL_NUMERIC && !isfinite(num))) {
        m->kind = E2E_VAL_NONFINITE;
        m->num = NAN;
        m->nonfinite_in_series++;
        t->nonfinite_count++;
        if (raw_str != nullptr) {
            copy_bounded(m->str, sizeof(m->str), raw_str, strlen(raw_str));
        }
        if (push_to_series) {
            (void)metric_push_series(m, NAN);
        }
        return;
    }
    if (kind == E2E_VAL_NUMERIC) {
        if (m->kind != E2E_VAL_NONFINITE) {
            m->kind = E2E_VAL_NUMERIC;
        }
        m->num = num;
        t->numeric_count++;
        if (raw_str != nullptr) {
            copy_bounded(m->str, sizeof(m->str), raw_str, strlen(raw_str));
        }
        if (push_to_series) {
            (void)metric_push_series(m, num);
        }
        return;
    }
    if (m->series_len == 0u && m->kind != E2E_VAL_NONFINITE) {
        m->kind = E2E_VAL_STRING;
    }
    if (raw_str != nullptr) {
        copy_bounded(m->str, sizeof(m->str), raw_str, strlen(raw_str));
    }
}

static void e2e_table_merge(E2eMetricTable *dst, const E2eMetricTable *src) {
    for (size_t i = 0u; i < src->count; i++) {
        const E2eMetric *m = &src->items[i];
        if (m->series_len > 0u) {
            bool pushed_nonfinite = false;
            for (size_t s = 0u; s < m->series_len; s++) {
                double v = m->series[s];
                if (isfinite(v)) {
                    record_parsed_value(dst, m->key, E2E_VAL_NUMERIC, v, m->str, true);
                } else {
                    record_parsed_value(dst, m->key, E2E_VAL_NONFINITE, NAN, m->str, true);
                    pushed_nonfinite = true;
                }
            }
            if (m->kind == E2E_VAL_NONFINITE && !pushed_nonfinite) {
                record_parsed_value(dst, m->key, E2E_VAL_NONFINITE, NAN, m->str, false);
            }
        } else {
            record_parsed_value(dst, m->key, m->kind, m->num, m->str, false);
        }
    }
}

static void classify_token(const char *raw,
                           size_t raw_len,
                           bool json_bools,
                           E2eValueKind *out_kind,
                           double *out_num,
                           char *out_str,
                           size_t out_str_cap) {
    size_t ts = 0u;
    size_t tl = 0u;
    trim_span(raw, raw_len, &ts, &tl);
    const char *p = raw + ts;
    if (tl >= 2u && ((p[0] == '"' && p[tl - 1u] == '"') || (p[0] == '\'' && p[tl - 1u] == '\''))) {
        p++;
        tl -= 2u;
        trim_span(p, tl, &ts, &tl);
        p += ts;
    }

    char buf[E2E_STR_CAP];
    copy_bounded(buf, sizeof(buf), p, tl);
    copy_bounded(out_str, out_str_cap, p, tl);

    if (buf[0] == '\0') {
        *out_kind = E2E_VAL_STRING;
        *out_num = 0.0;
        return;
    }
    if (is_nonfinite_token(buf)) {
        *out_kind = E2E_VAL_NONFINITE;
        *out_num = NAN;
        return;
    }
    if (json_bools) {
        if (strcmp(buf, "true") == 0) {
            *out_kind = E2E_VAL_NUMERIC;
            *out_num = 1.0;
            return;
        }
        if (strcmp(buf, "false") == 0) {
            *out_kind = E2E_VAL_NUMERIC;
            *out_num = 0.0;
            return;
        }
    }
    char *end = nullptr;
    errno = 0;
    double val = strtod(buf, &end);
    if (end != buf && *end == '\0') {
        if (!isfinite(val)) {
            *out_kind = E2E_VAL_NONFINITE;
            *out_num = NAN;
        } else {
            *out_kind = E2E_VAL_NUMERIC;
            *out_num = val;
        }
        return;
    }
    *out_kind = E2E_VAL_STRING;
    *out_num = 0.0;
}

static size_t skip_ws(const char *s, size_t pos, size_t len) {
    while (pos < len && isspace((unsigned char)s[pos]) != 0) {
        pos++;
    }
    return pos;
}

static bool parse_json_string_token(const char *s, size_t len, size_t *io_pos, char *out, size_t out_cap) {
    size_t pos = *io_pos;
    if (pos >= len || s[pos] != '"') {
        return false;
    }
    pos++;
    size_t w = 0u;
    while (pos < len) {
        char c = s[pos++];
        if (c == '\\') {
            if (pos >= len) {
                return false;
            }
            char esc = s[pos++];
            char rep = esc;
            if (esc == 'n') {
                rep = '\n';
            } else if (esc == 't') {
                rep = '\t';
            } else if (esc == 'r') {
                rep = '\r';
            }
            if (w + 1u < out_cap) {
                out[w++] = rep;
            }
            continue;
        }
        if (c == '"') {
            if (out_cap > 0u) {
                out[w < out_cap ? w : out_cap - 1u] = '\0';
            }
            *io_pos = pos;
            return true;
        }
        if (w + 1u < out_cap) {
            out[w++] = c;
        }
    }
    return false;
}

static bool parse_json_value(E2eMetricTable *t,
                             const char *s,
                             size_t len,
                             size_t *io_pos,
                             const char *prefix,
                             const char *leaf,
                             int depth);

static bool parse_json_object(E2eMetricTable *t,
                              const char *s,
                              size_t len,
                              size_t *io_pos,
                              const char *prefix,
                              int depth) {
    size_t pos = skip_ws(s, *io_pos, len);
    if (pos >= len || s[pos] != '{' || depth > 32) {
        return false;
    }
    pos++;
    pos = skip_ws(s, pos, len);
    if (pos < len && s[pos] == '}') {
        *io_pos = pos + 1u;
        return true;
    }
    for (;;) {
        pos = skip_ws(s, pos, len);
        char key_buf[E2E_KEY_CAP];
        if (!parse_json_string_token(s, len, &pos, key_buf, sizeof(key_buf))) {
            return false;
        }
        pos = skip_ws(s, pos, len);
        if (pos >= len || s[pos] != ':') {
            return false;
        }
        pos++;
        pos = skip_ws(s, pos, len);

        char full_key[E2E_KEY_CAP];
        if (prefix != nullptr && prefix[0] != '\0') {
            snprintf(full_key, sizeof(full_key), "%.62s.%.62s", prefix, key_buf);
        } else {
            copy_bounded(full_key, sizeof(full_key), key_buf, strlen(key_buf));
        }

        if (!parse_json_value(t, s, len, &pos, full_key, key_buf, depth + 1)) {
            return false;
        }
        pos = skip_ws(s, pos, len);
        if (pos < len && s[pos] == ',') {
            pos++;
            continue;
        }
        if (pos < len && s[pos] == '}') {
            *io_pos = pos + 1u;
            return true;
        }
        return false;
    }
}

static bool parse_json_array(E2eMetricTable *t,
                             const char *s,
                             size_t len,
                             size_t *io_pos,
                             const char *prefix,
                             int depth) {
    size_t pos = skip_ws(s, *io_pos, len);
    if (pos >= len || s[pos] != '[' || depth > 32) {
        return false;
    }
    pos++;
    pos = skip_ws(s, pos, len);
    if (pos < len && s[pos] == ']') {
        *io_pos = pos + 1u;
        return true;
    }
    for (;;) {
        pos = skip_ws(s, pos, len);
        if (!parse_json_value(t, s, len, &pos, prefix, nullptr, depth + 1)) {
            return false;
        }
        pos = skip_ws(s, pos, len);
        if (pos < len && s[pos] == ',') {
            pos++;
            continue;
        }
        if (pos < len && s[pos] == ']') {
            *io_pos = pos + 1u;
            return true;
        }
        return false;
    }
}

static bool parse_json_value(E2eMetricTable *t,
                             const char *s,
                             size_t len,
                             size_t *io_pos,
                             const char *prefix,
                             const char *leaf,
                             int depth) {
    size_t pos = skip_ws(s, *io_pos, len);
    if (pos >= len) {
        return false;
    }
    if (s[pos] == '{') {
        return parse_json_object(t, s, len, io_pos, prefix, depth);
    }
    if (s[pos] == '[') {
        return parse_json_array(t, s, len, io_pos, prefix, depth);
    }
    if (s[pos] == '"') {
        char sval[1024];
        if (!parse_json_string_token(s, len, &pos, sval, sizeof(sval))) {
            return false;
        }
        size_t ts = 0u;
        size_t tl = 0u;
        trim_span(sval, strlen(sval), &ts, &tl);
        char trimmed[E2E_STR_CAP];
        copy_bounded(trimmed, sizeof(trimmed), sval + ts, tl);
        E2eValueKind kind = E2E_VAL_STRING;
        double num = 0.0;
        char clean[E2E_STR_CAP];
        if (is_nonfinite_token(trimmed)) {
            kind = E2E_VAL_NONFINITE;
            num = NAN;
            copy_bounded(clean, sizeof(clean), trimmed, strlen(trimmed));
        } else {
            copy_bounded(clean, sizeof(clean), sval, strlen(sval));
        }
        bool push_ser = (kind == E2E_VAL_NONFINITE);
        if (prefix != nullptr && prefix[0] != '\0') {
            record_parsed_value(t, prefix, kind, num, clean, push_ser);
        }
        if (leaf != nullptr && leaf[0] != '\0' && (prefix == nullptr || strcmp(prefix, leaf) != 0)) {
            record_parsed_value(t, leaf, kind, num, clean, push_ser);
        }
        *io_pos = pos;
        return true;
    }
    size_t start = pos;
    while (pos < len && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' && isspace((unsigned char)s[pos]) == 0) {
        pos++;
    }
    if (pos == start) {
        return false;
    }
    E2eValueKind kind = E2E_VAL_STRING;
    double num = 0.0;
    char clean[E2E_STR_CAP];
    classify_token(s + start, pos - start, true, &kind, &num, clean, sizeof(clean));
    if (strcmp(clean, "null") != 0) {
        bool push_ser = (kind == E2E_VAL_NUMERIC || kind == E2E_VAL_NONFINITE);
        if (prefix != nullptr && prefix[0] != '\0') {
            record_parsed_value(t, prefix, kind, num, clean, push_ser);
        }
        if (leaf != nullptr && leaf[0] != '\0' && (prefix == nullptr || strcmp(prefix, leaf) != 0)) {
            record_parsed_value(t, leaf, kind, num, clean, push_ser);
        }
    }
    *io_pos = pos;
    return true;
}

static bool parse_json_object_staged(E2eMetricTable *dst,
                                     const char *s,
                                     size_t len,
                                     size_t *io_pos) {
    E2eMetricTable staged;
    e2e_table_init(&staged);
    size_t pos = *io_pos;
    if (!parse_json_object(&staged, s, len, &pos, "", 0)) {
        e2e_table_free(&staged);
        return false;
    }
    e2e_table_merge(dst, &staged);
    e2e_table_free(&staged);
    *io_pos = pos;
    return true;
}

static bool parse_json_array_staged(E2eMetricTable *dst,
                                    const char *s,
                                    size_t len,
                                    size_t *io_pos) {
    E2eMetricTable staged;
    e2e_table_init(&staged);
    size_t pos = *io_pos;
    if (!parse_json_array(&staged, s, len, &pos, "", 0)) {
        e2e_table_free(&staged);
        return false;
    }
    e2e_table_merge(dst, &staged);
    e2e_table_free(&staged);
    *io_pos = pos;
    return true;
}

typedef struct LineSpan {
    size_t start;
    size_t len;
    bool   consumed_by_csv;
} LineSpan;

static size_t split_csv_cells(const char *line, size_t len, const char *starts[E2E_MAX_CSV_COLS], size_t lens[E2E_MAX_CSV_COLS]) {
    size_t count = 0u;
    size_t i = 0u;
    while (i <= len) {
        if (count >= E2E_MAX_CSV_COLS) {
            return 0u;
        }
        size_t seg_start = i;
        bool in_quotes = false;
        while (i < len) {
            if (line[i] == '"') {
                in_quotes = !in_quotes;
            } else if (line[i] == ',' && !in_quotes) {
                break;
            }
            i++;
        }
        starts[count] = line + seg_start;
        lens[count] = i - seg_start;
        count++;
        if (i >= len) {
            break;
        }
        i++;
    }
    return count;
}

static bool is_valid_csv_header_cell(const char *cell, size_t cell_len, char *out_name, size_t out_cap) {
    size_t ts = 0u;
    size_t tl = 0u;
    trim_span(cell, cell_len, &ts, &tl);
    const char *p = cell + ts;
    if (tl >= 2u && p[0] == '"' && p[tl - 1u] == '"') {
        p++;
        tl -= 2u;
        trim_span(p, tl, &ts, &tl);
        p += ts;
    }
    if (tl == 0u || tl >= out_cap) {
        return false;
    }
    if (!is_ident_start(p[0])) {
        return false;
    }
    for (size_t i = 1u; i < tl; i++) {
        if (!is_ident_char(p[i])) {
            return false;
        }
    }
    copy_bounded(out_name, out_cap, p, tl);
    return true;
}

static bool has_unquoted_char(const char *s, size_t len, char target) {
    bool in_quotes = false;
    for (size_t i = 0u; i < len; i++) {
        if (s[i] == '"') {
            in_quotes = !in_quotes;
        } else if (s[i] == target && !in_quotes) {
            return true;
        }
    }
    return false;
}

static void parse_kv_line(E2eMetricTable *t, const char *line, size_t len) {
    size_t i = 0u;
    while (i < len) {
        if (line[i] == '[') {
            while (i < len && line[i] != ']') {
                i++;
            }
            if (i < len) {
                i++;
            }
            continue;
        }
        if (is_ident_start(line[i]) &&
            (i == 0u || isspace((unsigned char)line[i - 1u]) != 0 ||
             line[i - 1u] == ',' || line[i - 1u] == ';' ||
             line[i - 1u] == ']' || line[i - 1u] == '(')) {
            size_t kstart = i;
            i++;
            while (i < len && is_ident_char(line[i])) {
                i++;
            }
            size_t klen = i - kstart;
            size_t after_key = i;
            while (after_key < len && (line[after_key] == ' ' || line[after_key] == '\t')) {
                after_key++;
            }
            char sep = '\0';
            if (after_key < len && line[after_key] == '=') {
                sep = '=';
                i = after_key + 1u;
                while (i < len && (line[i] == ' ' || line[i] == '\t')) {
                    i++;
                }
            } else if (after_key < len && line[after_key] == ':' &&
                       (after_key + 1u >= len || line[after_key + 1u] != '/')) {
                sep = ':';
                i = after_key + 1u;
                while (i < len && (line[i] == ' ' || line[i] == '\t')) {
                    i++;
                }
            }
            if (sep != '\0' && klen > 0u && klen < E2E_KEY_CAP) {
                char key[E2E_KEY_CAP];
                copy_bounded(key, sizeof(key), line + kstart, klen);

                size_t vstart = i;
                size_t vlen = 0u;
                bool was_quoted = false;
                if (i < len && (line[i] == '"' || line[i] == '\'')) {
                    was_quoted = true;
                    char q = line[i++];
                    vstart = i;
                    while (i < len && line[i] != q) {
                        i++;
                    }
                    vlen = i - vstart;
                    if (i < len && line[i] == q) {
                        i++;
                    }
                } else {
                    while (i < len && isspace((unsigned char)line[i]) == 0 &&
                           line[i] != ',' && line[i] != ';' &&
                           line[i] != ')' && line[i] != ']' &&
                           line[i] != '{' && line[i] != '}') {
                        i++;
                    }
                    vlen = i - vstart;
                }
                if (sep == ':' && !was_quoted && vlen > 0u) {
                    if (memchr(line + vstart, '=', vlen) != nullptr ||
                        line[vstart + vlen - 1u] == ':') {
                        i = after_key + 1u;
                        continue;
                    }
                }
                if (vlen > 0u) {
                    E2eValueKind kind = E2E_VAL_STRING;
                    double num = 0.0;
                    char clean[E2E_STR_CAP];
                    classify_token(line + vstart, vlen, false, &kind, &num, clean, sizeof(clean));
                    bool push_ser = (kind == E2E_VAL_NUMERIC || kind == E2E_VAL_NONFINITE);
                    record_parsed_value(t, key, kind, num, clean, push_ser);
                }
                continue;
            }
        }
        i++;
    }
}

static bool find_matching_close(const char *buf,
                                size_t len,
                                size_t start,
                                char open_ch,
                                char close_ch,
                                size_t *out_close) {
    size_t depth = 0u;
    bool in_dq = false;
    for (size_t i = start; i < len; i++) {
        char c = buf[i];
        if (c == '\n' || c == '\r') {
            in_dq = false;
            continue;
        }
        if (in_dq) {
            if (c == '\\' && i + 1u < len && buf[i + 1u] != '\n' && buf[i + 1u] != '\r') {
                i++;
                continue;
            }
            if (c == '"') {
                in_dq = false;
            }
            continue;
        }
        if (c == '"') {
            in_dq = true;
            continue;
        }
        if (c == open_ch) {
            depth++;
        } else if (c == close_ch) {
            if (depth > 0u) {
                depth--;
            }
            if (depth == 0u) {
                *out_close = i;
                return true;
            }
        }
    }
    return false;
}

static void e2e_table_parse(E2eMetricTable *t, const char *buf, size_t len) {
    if (buf == nullptr || len == 0u) {
        return;
    }

    size_t line_cap = 64u;
    size_t line_count = 0u;
    LineSpan *lines = (LineSpan *)malloc(line_cap * sizeof(LineSpan));
    if (lines == nullptr) {
        return;
    }

    size_t pos = 0u;
    while (pos < len) {
        size_t lstart = pos;
        while (pos < len && buf[pos] != '\n' && buf[pos] != '\r') {
            pos++;
        }
        if (line_count == line_cap) {
            size_t nc = line_cap * 2u;
            LineSpan *grown = (LineSpan *)realloc(lines, nc * sizeof(LineSpan));
            if (grown == nullptr) {
                break;
            }
            lines = grown;
            line_cap = nc;
        }
        lines[line_count++] = (LineSpan){.start = lstart, .len = pos - lstart, .consumed_by_csv = false};
        if (pos < len && buf[pos] == '\r') {
            pos++;
        }
        if (pos < len && buf[pos] == '\n') {
            pos++;
        }
    }

    // Pass 1: CSV header + data tables
    for (size_t li = 0u; li < line_count; li++) {
        if (lines[li].consumed_by_csv || lines[li].len == 0u) {
            continue;
        }
        const char *lptr = buf + lines[li].start;
        size_t llen = lines[li].len;
        if (memchr(lptr, ',', llen) == nullptr || memchr(lptr, '=', llen) != nullptr || memchr(lptr, '{', llen) != nullptr) {
            continue;
        }
        const char *h_starts[E2E_MAX_CSV_COLS];
        size_t h_lens[E2E_MAX_CSV_COLS];
        size_t cols = split_csv_cells(lptr, llen, h_starts, h_lens);
        if (cols < 2u) {
            continue;
        }
        char col_names[E2E_MAX_CSV_COLS][E2E_KEY_CAP];
        bool ok_hdr = true;
        for (size_t c = 0u; c < cols; c++) {
            if (!is_valid_csv_header_cell(h_starts[c], h_lens[c], col_names[c], E2E_KEY_CAP)) {
                ok_hdr = false;
                break;
            }
        }
        if (!ok_hdr) {
            continue;
        }

        // Find next non-empty line and check if it is a matching CSV data row
        size_t next_li = li + 1u;
        while (next_li < line_count && lines[next_li].len == 0u) {
            next_li++;
        }
        if (next_li >= line_count) {
            continue;
        }
        const char *dptr = buf + lines[next_li].start;
        size_t dlen = lines[next_li].len;
        if (dptr[0] == '{' || has_unquoted_char(dptr, dlen, '=')) {
            continue;
        }
        const char *d_starts[E2E_MAX_CSV_COLS];
        size_t d_lens[E2E_MAX_CSV_COLS];
        size_t dcols = split_csv_cells(dptr, dlen, d_starts, d_lens);
        if (dcols != cols) {
            continue;
        }
        bool has_numeric = false;
        for (size_t c = 0u; c < dcols; c++) {
            E2eValueKind kind = E2E_VAL_STRING;
            double num = 0.0;
            char clean[E2E_STR_CAP];
            classify_token(d_starts[c], d_lens[c], false, &kind, &num, clean, sizeof(clean));
            if (kind == E2E_VAL_NUMERIC || kind == E2E_VAL_NONFINITE) {
                has_numeric = true;
                break;
            }
        }
        if (!has_numeric) {
            continue;
        }

        lines[li].consumed_by_csv = true;
        for (size_t rli = next_li; rli < line_count; rli++) {
            if (lines[rli].len == 0u) {
                continue;
            }
            const char *rptr = buf + lines[rli].start;
            size_t rlen = lines[rli].len;
            if (rptr[0] == '{' || has_unquoted_char(rptr, rlen, '=')) {
                break;
            }
            const char *r_starts[E2E_MAX_CSV_COLS];
            size_t r_lens[E2E_MAX_CSV_COLS];
            size_t rcols = split_csv_cells(rptr, rlen, r_starts, r_lens);
            if (rcols != cols) {
                break;
            }
            lines[rli].consumed_by_csv = true;
            for (size_t c = 0u; c < cols; c++) {
                E2eValueKind kind = E2E_VAL_STRING;
                double num = 0.0;
                char clean[E2E_STR_CAP];
                classify_token(r_starts[c], r_lens[c], false, &kind, &num, clean, sizeof(clean));
                bool push_ser = (kind == E2E_VAL_NUMERIC || kind == E2E_VAL_NONFINITE);
                record_parsed_value(t, col_names[c], kind, num, clean, push_ser);
            }
        }
    }

    // Pass 2: JSON objects/arrays (JSON / JSONL / embedded JSON) and KV lines
    for (size_t li = 0u; li < line_count; li++) {
        if (lines[li].consumed_by_csv || lines[li].len == 0u) {
            continue;
        }
        size_t cur = lines[li].start;
        size_t line_end = lines[li].start + lines[li].len;
        while (cur < line_end) {
            size_t jcand = line_end;
            bool in_dq = false;
            for (size_t k = cur; k < line_end; k++) {
                char c = buf[k];
                if (c == '"' && !(k > cur && buf[k - 1u] == '\\')) {
                    in_dq = !in_dq;
                    continue;
                }
                if (in_dq) {
                    continue;
                }
                if (c == '{') {
                    jcand = k;
                    break;
                }
                if (c == '[') {
                    bool prev_ok = (k == cur || isspace((unsigned char)buf[k - 1u]) != 0 ||
                                    buf[k - 1u] == '}' || buf[k - 1u] == ']');
                    if (prev_ok) {
                        size_t after = skip_ws(buf, k + 1u, len);
                        if (after < len && (buf[after] == '{' || buf[after] == '[')) {
                            jcand = k;
                            break;
                        }
                    }
                }
            }

            if (jcand > cur) {
                parse_kv_line(t, buf + cur, jcand - cur);
            }
            if (jcand >= line_end) {
                break;
            }

            size_t jpos = jcand;
            bool parsed_json = false;
            if (buf[jcand] == '{') {
                parsed_json = parse_json_object_staged(t, buf, len, &jpos);
            } else {
                parsed_json = parse_json_array_staged(t, buf, len, &jpos);
            }

            if (parsed_json) {
                cur = jpos;
                if (cur > line_end) {
                    while (li + 1u < line_count && lines[li + 1u].start < cur) {
                        li++;
                    }
                    line_end = lines[li].start + lines[li].len;
                    if (cur >= line_end) {
                        break;
                    }
                }
            } else {
                char open_ch = buf[jcand];
                char close_ch = (open_ch == '{') ? '}' : ']';
                size_t close_pos = 0u;
                if (find_matching_close(buf, len, jcand, open_ch, close_ch, &close_pos)) {
                    cur = close_pos + 1u;
                    if (cur > line_end) {
                        while (li + 1u < line_count && lines[li + 1u].start < cur) {
                            li++;
                        }
                        line_end = lines[li].start + lines[li].len;
                        if (cur >= line_end) {
                            break;
                        }
                    }
                } else {
                    cur = line_end;
                }
            }
        }
    }

    free(lines);
}

static char *slurp_stream(FILE *fp, size_t *out_len) {
    size_t cap = 4096u;
    size_t len = 0u;
    char *buf = (char *)malloc(cap);
    if (buf == nullptr) {
        return nullptr;
    }
    for (;;) {
        if (len + 4096u > E2E_MAX_FILE_BYTES) {
            fprintf(stderr, "e2e_assert: input exceeds max size (%zu bytes)\n", E2E_MAX_FILE_BYTES);
            free(buf);
            return nullptr;
        }
        if (len + 4096u > cap) {
            size_t nc = cap * 2u;
            char *grown = (char *)realloc(buf, nc);
            if (grown == nullptr) {
                free(buf);
                return nullptr;
            }
            buf = grown;
            cap = nc;
        }
        size_t n = fread(buf + len, 1u, 4096u - 1u, fp);
        len += n;
        if (n < 4096u - 1u) {
            break;
        }
    }
    buf[len] = '\0';
    *out_len = len;
    return buf;
}

static char *slurp_file_path(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (fp == nullptr) {
        fprintf(stderr, "e2e_assert: cannot open '%s': %s\n", path, strerror(errno));
        return nullptr;
    }
    char *buf = slurp_stream(fp, out_len);
    fclose(fp);
    return buf;
}

static bool load_table_from_source(const char *file_path, bool use_stdin, E2eMetricTable *out_table) {
    e2e_table_init(out_table);
    size_t len = 0u;
    char *buf = nullptr;
    if (use_stdin) {
        buf = slurp_stream(stdin, &len);
    } else if (file_path != nullptr) {
        buf = slurp_file_path(file_path, &len);
    } else {
        fprintf(stderr, "e2e_assert: either --file=<path> or --stdin is required\n");
        return false;
    }
    if (buf == nullptr) {
        return false;
    }
    e2e_table_parse(out_table, buf, len);
    free(buf);
    return true;
}

static bool parse_double_strict(const char *s, double *out) {
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    char *end = nullptr;
    errno = 0;
    double v = strtod(s, &end);
    if (end == s || *end != '\0' || !isfinite(v)) {
        return false;
    }
    *out = v;
    return true;
}

static bool parse_size_strict(const char *s, size_t *out) {
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    const char *p = s;
    if (*p == '-') {
        return false;
    }
    if (*p == '+') {
        p++;
    }
    if (*p == '\0') {
        return false;
    }
    for (const char *q = p; *q != '\0'; q++) {
        if (!isdigit((unsigned char)*q)) {
            return false;
        }
    }
    char *end = nullptr;
    errno = 0;
    unsigned long long v = strtoull(p, &end, 10);
    if (errno == ERANGE || end == p || *end != '\0' || v > (unsigned long long)SIZE_MAX) {
        return false;
    }
    *out = (size_t)v;
    return true;
}

typedef enum CheckOp : uint8_t {
    OP_REQUIRE = 0u,
    OP_FINITE,
    OP_GE,
    OP_LE,
    OP_GT,
    OP_LT,
    OP_EQ,
    OP_APPROX,
    OP_STR_EQ,
    OP_MIN_ROWS,
    OP_KEY_GT,
} CheckOp;

typedef struct CheckRule {
    CheckOp op;
    char    key[E2E_KEY_CAP];
    char    key2[E2E_KEY_CAP];
    double  val;
    double  tol;
    size_t  size_val;
    char    expected[E2E_STR_CAP];
} CheckRule;

static bool split_kv_arg(const char *arg, char *out_k, size_t kcap, const char **out_rest) {
    const char *colon = strchr(arg, ':');
    if (colon == nullptr || colon == arg) {
        return false;
    }
    copy_bounded(out_k, kcap, arg, (size_t)(colon - arg));
    *out_rest = colon + 1;
    return true;
}

static bool split_kvt_arg(const char *arg, char *out_k, size_t kcap, double *out_v, double *out_t) {
    const char *c1 = strchr(arg, ':');
    if (c1 == nullptr || c1 == arg) {
        return false;
    }
    const char *c2 = strchr(c1 + 1, ':');
    if (c2 == nullptr || c2 == c1 + 1) {
        return false;
    }
    copy_bounded(out_k, kcap, arg, (size_t)(c1 - arg));
    char vbuf[E2E_STR_CAP];
    copy_bounded(vbuf, sizeof(vbuf), c1 + 1, (size_t)(c2 - (c1 + 1)));
    return parse_double_strict(vbuf, out_v) && parse_double_strict(c2 + 1, out_t);
}

static bool eval_check_rules(const E2eMetricTable *t,
                             bool finite_all,
                             const CheckRule *rules,
                             size_t rule_count,
                             bool quiet) {
    bool ok = true;
    if (finite_all) {
        if (t->numeric_count == 0u) {
            if (!quiet) {
                fprintf(stderr, "FAIL: --finite-all: zero numeric metrics parsed\n");
            }
            ok = false;
        }
        if (t->nonfinite_count > 0u) {
            if (!quiet) {
                fprintf(stderr, "FAIL: --finite-all: detected %zu non-finite (NaN/Inf) value(s)\n", t->nonfinite_count);
            }
            ok = false;
        }
    }
    for (size_t i = 0u; i < rule_count; i++) {
        const CheckRule *r = &rules[i];
        const E2eMetric *m = e2e_table_find(t, r->key);
        if (m == nullptr) {
            if (!quiet) {
                fprintf(stderr, "FAIL: missing required key '%s'\n", r->key);
            }
            ok = false;
            continue;
        }
        if (r->op == OP_REQUIRE) {
            continue;
        }
        if (r->op == OP_STR_EQ) {
            if (strcmp(m->str, r->expected) != 0) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: key '%s' string '%s' != '%s'\n", r->key, m->str, r->expected);
                }
                ok = false;
            }
            continue;
        }
        if (r->op == OP_MIN_ROWS) {
            size_t need = r->size_val;
            if (m->series_len < need) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: key '%s' series rows %zu < %zu\n", r->key, m->series_len, need);
                }
                ok = false;
            }
            continue;
        }
        if (r->op == OP_KEY_GT) {
            const E2eMetric *m2 = e2e_table_find(t, r->key2);
            if (m2 == nullptr) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: missing required comparison key '%s'\n", r->key2);
                }
                ok = false;
                continue;
            }
            if (m->kind != E2E_VAL_NUMERIC || !isfinite(m->num) || m->nonfinite_in_series > 0u ||
                m2->kind != E2E_VAL_NUMERIC || !isfinite(m2->num) || m2->nonfinite_in_series > 0u) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: --key-gt '%s:%s' requires finite numeric values\n", r->key, r->key2);
                }
                ok = false;
                continue;
            }
            if (!(m->num > m2->num)) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: --key-gt '%s' (%.12g) <= '%s' (%.12g)\n",
                            r->key, m->num, r->key2, m2->num);
                }
                ok = false;
            }
            continue;
        }
        if (m->kind != E2E_VAL_NUMERIC || !isfinite(m->num) || m->nonfinite_in_series > 0u) {
            if (!quiet) {
                fprintf(stderr, "FAIL: key '%s' is not finite numeric (kind=%u, raw='%s')\n",
                        r->key, (unsigned)m->kind, m->str);
            }
            ok = false;
            continue;
        }
        double v = m->num;
        bool pass = true;
        if (r->op == OP_FINITE) {
            pass = isfinite(v);
        } else if (r->op == OP_GE) {
            pass = (v >= r->val);
        } else if (r->op == OP_LE) {
            pass = (v <= r->val);
        } else if (r->op == OP_GT) {
            pass = (v > r->val);
        } else if (r->op == OP_LT) {
            pass = (v < r->val);
        } else if (r->op == OP_EQ) {
            pass = (fabs(v - r->val) <= 1e-12);
        } else if (r->op == OP_APPROX) {
            pass = (fabs(v - r->val) <= r->tol);
        }
        if (!pass) {
            if (!quiet) {
                fprintf(stderr, "FAIL: key '%s' value %.12g failed constraint (target %.12g, tol %.12g)\n",
                        r->key, v, r->val, r->tol);
            }
            ok = false;
        }
    }
    return ok;
}

static int cmd_check(int argc, char **argv, int start_idx) {
    const char *file_path = nullptr;
    bool use_stdin = false;
    bool finite_all = false;
    CheckRule rules[E2E_MAX_RULES];
    size_t rule_count = 0u;

    for (int i = start_idx; i < argc; i++) {
        const char *a = argv[i];
        if (strncmp(a, "--file=", 7u) == 0) {
            file_path = a + 7;
        } else if (strcmp(a, "--stdin") == 0) {
            use_stdin = true;
        } else if (strcmp(a, "--finite-all") == 0) {
            finite_all = true;
        } else if (rule_count >= E2E_MAX_RULES) {
            fprintf(stderr, "e2e_assert check: too many rules (max %zu)\n", E2E_MAX_RULES);
            return 2;
        } else if (strncmp(a, "--require=", 10u) == 0) {
            CheckRule *r = &rules[rule_count++];
            memset(r, 0, sizeof(*r));
            r->op = OP_REQUIRE;
            copy_bounded(r->key, sizeof(r->key), a + 10, strlen(a + 10));
        } else if (strncmp(a, "--finite=", 9u) == 0) {
            CheckRule *r = &rules[rule_count++];
            memset(r, 0, sizeof(*r));
            r->op = OP_FINITE;
            copy_bounded(r->key, sizeof(r->key), a + 9, strlen(a + 9));
        } else if (strncmp(a, "--ge=", 5u) == 0 || strncmp(a, "--le=", 5u) == 0 ||
                   strncmp(a, "--gt=", 5u) == 0 || strncmp(a, "--lt=", 5u) == 0 ||
                   strncmp(a, "--eq=", 5u) == 0) {
            CheckRule *r = &rules[rule_count++];
            memset(r, 0, sizeof(*r));
            if (strncmp(a, "--ge=", 5u) == 0) {
                r->op = OP_GE;
            } else if (strncmp(a, "--le=", 5u) == 0) {
                r->op = OP_LE;
            } else if (strncmp(a, "--gt=", 5u) == 0) {
                r->op = OP_GT;
            } else if (strncmp(a, "--lt=", 5u) == 0) {
                r->op = OP_LT;
            } else {
                r->op = OP_EQ;
            }
            const char *rest = nullptr;
            if (!split_kv_arg(a + 5, r->key, sizeof(r->key), &rest) || !parse_double_strict(rest, &r->val)) {
                fprintf(stderr, "e2e_assert check: invalid numeric rule '%s'\n", a);
                return 2;
            }
        } else if (strncmp(a, "--approx=", 9u) == 0) {
            CheckRule *r = &rules[rule_count++];
            memset(r, 0, sizeof(*r));
            r->op = OP_APPROX;
            if (!split_kvt_arg(a + 9, r->key, sizeof(r->key), &r->val, &r->tol)) {
                fprintf(stderr, "e2e_assert check: invalid --approx rule '%s'\n", a);
                return 2;
            }
        } else if (strncmp(a, "--str-eq=", 9u) == 0) {
            CheckRule *r = &rules[rule_count++];
            memset(r, 0, sizeof(*r));
            r->op = OP_STR_EQ;
            const char *rest = nullptr;
            if (!split_kv_arg(a + 9, r->key, sizeof(r->key), &rest)) {
                fprintf(stderr, "e2e_assert check: invalid --str-eq rule '%s'\n", a);
                return 2;
            }
            copy_bounded(r->expected, sizeof(r->expected), rest, strlen(rest));
        } else if (strncmp(a, "--min-rows=", 11u) == 0) {
            CheckRule *r = &rules[rule_count++];
            memset(r, 0, sizeof(*r));
            r->op = OP_MIN_ROWS;
            const char *rest = nullptr;
            if (!split_kv_arg(a + 11, r->key, sizeof(r->key), &rest) || !parse_size_strict(rest, &r->size_val)) {
                fprintf(stderr, "e2e_assert check: invalid --min-rows rule '%s'\n", a);
                return 2;
            }
        } else if (strncmp(a, "--key-gt=", 9u) == 0) {
            CheckRule *r = &rules[rule_count++];
            memset(r, 0, sizeof(*r));
            r->op = OP_KEY_GT;
            const char *rest = nullptr;
            if (!split_kv_arg(a + 9, r->key, sizeof(r->key), &rest) || rest[0] == '\0') {
                fprintf(stderr, "e2e_assert check: invalid --key-gt rule '%s'\n", a);
                return 2;
            }
            copy_bounded(r->key2, sizeof(r->key2), rest, strlen(rest));
        } else {
            fprintf(stderr, "e2e_assert check: unknown option '%s'\n", a);
            return 2;
        }
    }

    E2eMetricTable tbl;
    if (!load_table_from_source(file_path, use_stdin, &tbl)) {
        e2e_table_free(&tbl);
        return 1;
    }
    bool ok = eval_check_rules(&tbl, finite_all, rules, rule_count, false);
    e2e_table_free(&tbl);
    return ok ? 0 : 1;
}

typedef struct OrderRule {
    char key[E2E_KEY_CAP];
    char op[8];
} OrderRule;

typedef struct WithinRule {
    char   key[E2E_KEY_CAP];
    double tol;
    bool   is_abs;
} WithinRule;

static bool eval_compare_impl(const E2eMetricTable *ref,
                              const E2eMetricTable *cand,
                              const char *l2_keys_csv,
                              const char *l2_series_key,
                              bool has_max_rel,
                              double max_l2_rel,
                              bool has_max_abs,
                              double max_l2_abs,
                              const char *vram_key,
                              bool has_vram_ratio,
                              double max_vram_ratio,
                              const char *speedup_key,
                              bool has_min_speedup,
                              double min_speedup,
                              const OrderRule *orders,
                              size_t order_count,
                              const WithinRule *withins,
                              size_t within_count,
                              bool quiet) {
    bool ok = true;

    if (l2_keys_csv != nullptr && l2_keys_csv[0] != '\0') {
        double sq_err = 0.0;
        double sq_ref = 0.0;
        const char *p = l2_keys_csv;
        while (*p != '\0') {
            const char *comma = strchr(p, ',');
            size_t klen = comma != nullptr ? (size_t)(comma - p) : strlen(p);
            char key[E2E_KEY_CAP];
            copy_bounded(key, sizeof(key), p, klen);
            const E2eMetric *rm = e2e_table_find(ref, key);
            const E2eMetric *cm = e2e_table_find(cand, key);
            if (rm == nullptr || cm == nullptr || rm->kind != E2E_VAL_NUMERIC || cm->kind != E2E_VAL_NUMERIC) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: compare --l2-keys missing/non-numeric key '%s'\n", key);
                }
                ok = false;
            } else {
                double diff = cm->num - rm->num;
                sq_err += diff * diff;
                sq_ref += rm->num * rm->num;
            }
            if (comma == nullptr) {
                break;
            }
            p = comma + 1;
        }
        double l2_abs = sqrt(sq_err);
        double denom = sqrt(sq_ref);
        if (denom < 1e-12) {
            denom = 1e-12;
        }
        double l2_rel = l2_abs / denom;
        if (has_max_abs && l2_abs > max_l2_abs) {
            if (!quiet) {
                fprintf(stderr, "FAIL: l2_abs=%.12g > max_l2_abs=%.12g\n", l2_abs, max_l2_abs);
            }
            ok = false;
        }
        if (has_max_rel && l2_rel > max_l2_rel) {
            if (!quiet) {
                fprintf(stderr, "FAIL: l2_rel=%.12g > max_l2_rel=%.12g\n", l2_rel, max_l2_rel);
            }
            ok = false;
        }
    }

    if (l2_series_key != nullptr && l2_series_key[0] != '\0') {
        const E2eMetric *rm = e2e_table_find(ref, l2_series_key);
        const E2eMetric *cm = e2e_table_find(cand, l2_series_key);
        if (rm == nullptr || cm == nullptr || rm->series_len == 0u || rm->series_len != cm->series_len ||
            rm->nonfinite_in_series > 0u || cm->nonfinite_in_series > 0u) {
            if (!quiet) {
                fprintf(stderr, "FAIL: compare --l2-series invalid or mismatched lengths for '%s'\n", l2_series_key);
            }
            ok = false;
        } else {
            double sq_err = 0.0;
            double sq_ref = 0.0;
            for (size_t i = 0u; i < rm->series_len; i++) {
                double diff = cm->series[i] - rm->series[i];
                sq_err += diff * diff;
                sq_ref += rm->series[i] * rm->series[i];
            }
            double l2_abs = sqrt(sq_err);
            double denom = sqrt(sq_ref);
            if (denom < 1e-12) {
                denom = 1e-12;
            }
            double l2_rel = l2_abs / denom;
            if (has_max_abs && l2_abs > max_l2_abs) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: series '%s' l2_abs=%.12g > %.12g\n", l2_series_key, l2_abs, max_l2_abs);
                }
                ok = false;
            }
            if (has_max_rel && l2_rel > max_l2_rel) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: series '%s' l2_rel=%.12g > %.12g\n", l2_series_key, l2_rel, max_l2_rel);
                }
                ok = false;
            }
        }
    }

    if (vram_key != nullptr && has_vram_ratio) {
        const E2eMetric *rm = e2e_table_find(ref, vram_key);
        const E2eMetric *cm = e2e_table_find(cand, vram_key);
        if (rm == nullptr || cm == nullptr || rm->kind != E2E_VAL_NUMERIC || cm->kind != E2E_VAL_NUMERIC || rm->num <= 0.0) {
            if (!quiet) {
                fprintf(stderr, "FAIL: compare --vram-key missing/invalid '%s'\n", vram_key);
            }
            ok = false;
        } else {
            double ratio = cm->num / rm->num;
            if (ratio > max_vram_ratio) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: vram ratio %.6g (cand=%.6g, ref=%.6g) > max %.6g\n",
                            ratio, cm->num, rm->num, max_vram_ratio);
                }
                ok = false;
            }
        }
    }

    if (speedup_key != nullptr && has_min_speedup) {
        const E2eMetric *rm = e2e_table_find(ref, speedup_key);
        const E2eMetric *cm = e2e_table_find(cand, speedup_key);
        if (rm == nullptr || cm == nullptr || rm->kind != E2E_VAL_NUMERIC || cm->kind != E2E_VAL_NUMERIC || cm->num <= 0.0) {
            if (!quiet) {
                fprintf(stderr, "FAIL: compare --speedup-key missing/invalid '%s'\n", speedup_key);
            }
            ok = false;
        } else {
            double speedup = rm->num / cm->num;
            if (speedup < min_speedup) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: speedup %.6g (ref=%.6g, cand=%.6g) < min %.6g\n",
                            speedup, rm->num, cm->num, min_speedup);
                }
                ok = false;
            }
        }
    }

    for (size_t i = 0u; i < order_count; i++) {
        const E2eMetric *rm = e2e_table_find(ref, orders[i].key);
        const E2eMetric *cm = e2e_table_find(cand, orders[i].key);
        if (rm == nullptr || cm == nullptr || rm->kind != E2E_VAL_NUMERIC || cm->kind != E2E_VAL_NUMERIC) {
            if (!quiet) {
                fprintf(stderr, "FAIL: --order missing/non-numeric '%s'\n", orders[i].key);
            }
            ok = false;
            continue;
        }
        bool pass = false;
        if (strcmp(orders[i].op, "lt") == 0) {
            pass = cm->num < rm->num;
        } else if (strcmp(orders[i].op, "le") == 0) {
            pass = cm->num <= rm->num;
        } else if (strcmp(orders[i].op, "gt") == 0) {
            pass = cm->num > rm->num;
        } else if (strcmp(orders[i].op, "ge") == 0) {
            pass = cm->num >= rm->num;
        } else {
            if (!quiet) {
                fprintf(stderr, "FAIL: unknown --order op '%s'\n", orders[i].op);
            }
            ok = false;
            continue;
        }
        if (!pass) {
            if (!quiet) {
                fprintf(stderr, "FAIL: --order '%s': cand=%.12g not %s ref=%.12g\n",
                        orders[i].key, cm->num, orders[i].op, rm->num);
            }
            ok = false;
        }
    }

    for (size_t i = 0u; i < within_count; i++) {
        const E2eMetric *rm = e2e_table_find(ref, withins[i].key);
        const E2eMetric *cm = e2e_table_find(cand, withins[i].key);
        if (rm == nullptr || cm == nullptr || rm->kind != E2E_VAL_NUMERIC || cm->kind != E2E_VAL_NUMERIC) {
            if (!quiet) {
                fprintf(stderr, "FAIL: --within missing/non-numeric '%s'\n", withins[i].key);
            }
            ok = false;
            continue;
        }
        double diff = fabs(cm->num - rm->num);
        if (withins[i].is_abs) {
            if (diff > withins[i].tol) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: --within-abs '%s': |%.12g - %.12g| = %.12g > %.12g\n",
                            withins[i].key, cm->num, rm->num, diff, withins[i].tol);
                }
                ok = false;
            }
        } else {
            double denom = fabs(rm->num);
            if (denom < 1e-12) {
                denom = 1e-12;
            }
            double rel = diff / denom;
            if (rel > withins[i].tol) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: --within-rel '%s': rel=%.12g (cand=%.12g, ref=%.12g) > %.12g\n",
                            withins[i].key, rel, cm->num, rm->num, withins[i].tol);
                }
                ok = false;
            }
        }
    }

    return ok;
}

static int cmd_compare(int argc, char **argv, int start_idx) {
    const char *ref_path = nullptr;
    const char *cand_path = nullptr;
    const char *l2_keys = nullptr;
    const char *l2_series = nullptr;
    const char *vram_key = nullptr;
    const char *speedup_key = nullptr;
    bool has_max_rel = false;
    double max_l2_rel = 0.0;
    bool has_max_abs = false;
    double max_l2_abs = 0.0;
    bool has_vram_ratio = false;
    double max_vram_ratio = 0.0;
    bool has_min_speedup = false;
    double min_speedup = 0.0;
    OrderRule orders[32];
    size_t order_count = 0u;
    WithinRule withins[32];
    size_t within_count = 0u;

    for (int i = start_idx; i < argc; i++) {
        const char *a = argv[i];
        if (strncmp(a, "--ref=", 6u) == 0) {
            ref_path = a + 6;
        } else if (strncmp(a, "--cand=", 7u) == 0) {
            cand_path = a + 7;
        } else if (strncmp(a, "--l2-keys=", 10u) == 0) {
            l2_keys = a + 10;
        } else if (strncmp(a, "--l2-series=", 12u) == 0) {
            l2_series = a + 12;
        } else if (strncmp(a, "--max-l2-rel=", 13u) == 0) {
            if (!parse_double_strict(a + 13, &max_l2_rel)) {
                return 2;
            }
            has_max_rel = true;
        } else if (strncmp(a, "--max-l2-abs=", 13u) == 0) {
            if (!parse_double_strict(a + 13, &max_l2_abs)) {
                return 2;
            }
            has_max_abs = true;
        } else if (strncmp(a, "--vram-key=", 11u) == 0) {
            vram_key = a + 11;
        } else if (strncmp(a, "--max-vram-ratio=", 17u) == 0) {
            if (!parse_double_strict(a + 17, &max_vram_ratio)) {
                return 2;
            }
            has_vram_ratio = true;
        } else if (strncmp(a, "--speedup-key=", 14u) == 0) {
            speedup_key = a + 14;
        } else if (strncmp(a, "--min-speedup=", 14u) == 0) {
            if (!parse_double_strict(a + 14, &min_speedup)) {
                return 2;
            }
            has_min_speedup = true;
        } else if (strncmp(a, "--order=", 8u) == 0 && order_count < 32u) {
            const char *rest = nullptr;
            OrderRule *ord = &orders[order_count++];
            if (!split_kv_arg(a + 8, ord->key, sizeof(ord->key), &rest)) {
                return 2;
            }
            copy_bounded(ord->op, sizeof(ord->op), rest, strlen(rest));
        } else if ((strncmp(a, "--within-rel=", 13u) == 0 || strncmp(a, "--within-abs=", 13u) == 0) && within_count < 32u) {
            const char *rest = nullptr;
            WithinRule *wr = &withins[within_count++];
            wr->is_abs = (strncmp(a, "--within-abs=", 13u) == 0);
            if (!split_kv_arg(a + 13, wr->key, sizeof(wr->key), &rest) || !parse_double_strict(rest, &wr->tol)) {
                return 2;
            }
        } else {
            fprintf(stderr, "e2e_assert compare: unknown option '%s'\n", a);
            return 2;
        }
    }

    if (ref_path == nullptr || cand_path == nullptr) {
        fprintf(stderr, "e2e_assert compare: --ref and --cand are required\n");
        return 2;
    }

    E2eMetricTable ref_tbl;
    E2eMetricTable cand_tbl;
    if (!load_table_from_source(ref_path, false, &ref_tbl)) {
        e2e_table_free(&ref_tbl);
        return 1;
    }
    if (!load_table_from_source(cand_path, false, &cand_tbl)) {
        e2e_table_free(&ref_tbl);
        e2e_table_free(&cand_tbl);
        return 1;
    }
    bool ok = eval_compare_impl(&ref_tbl, &cand_tbl,
                                l2_keys, l2_series,
                                has_max_rel, max_l2_rel,
                                has_max_abs, max_l2_abs,
                                vram_key, has_vram_ratio, max_vram_ratio,
                                speedup_key, has_min_speedup, min_speedup,
                                orders, order_count,
                                withins, within_count,
                                false);
    e2e_table_free(&ref_tbl);
    e2e_table_free(&cand_tbl);
    return ok ? 0 : 1;
}

static bool eval_physics_impl(const E2eMetricTable *t,
                              const char *momentum_key,
                              const char *newton3_pair,
                              const char *balance_pair,
                              const char *quat_keys,
                              const char *energy_bound,
                              double tol,
                              bool quiet) {
    bool ok = true;

    if (momentum_key != nullptr) {
        const E2eMetric *m = e2e_table_find(t, momentum_key);
        if (m == nullptr || m->kind != E2E_VAL_NUMERIC || !isfinite(m->num) || fabs(m->num) > tol) {
            if (!quiet) {
                fprintf(stderr, "FAIL: momentum residual '%s' failed (tol=%.6g)\n", momentum_key, tol);
            }
            ok = false;
        }
    }

    if (newton3_pair != nullptr) {
        char k1[E2E_KEY_CAP];
        const char *k2 = nullptr;
        if (!split_kv_arg(newton3_pair, k1, sizeof(k1), &k2)) {
            return false;
        }
        const E2eMetric *m1 = e2e_table_find(t, k1);
        const E2eMetric *m2 = e2e_table_find(t, k2);
        if (m1 == nullptr || m2 == nullptr || m1->kind != E2E_VAL_NUMERIC || m2->kind != E2E_VAL_NUMERIC) {
            if (!quiet) {
                fprintf(stderr, "FAIL: --newton3-pair missing/non-numeric (%s, %s)\n", k1, k2);
            }
            ok = false;
        } else if (fabs(m1->num + m2->num) > tol) {
            if (!quiet) {
                fprintf(stderr, "FAIL: Newton 3rd law |%.12g + %.12g| = %.12g > %.12g\n",
                        m1->num, m2->num, fabs(m1->num + m2->num), tol);
            }
            ok = false;
        }
    }

    if (balance_pair != nullptr) {
        char k1[E2E_KEY_CAP];
        const char *k2 = nullptr;
        if (!split_kv_arg(balance_pair, k1, sizeof(k1), &k2)) {
            return false;
        }
        const E2eMetric *m1 = e2e_table_find(t, k1);
        const E2eMetric *m2 = e2e_table_find(t, k2);
        if (m1 == nullptr || m2 == nullptr || m1->kind != E2E_VAL_NUMERIC || m2->kind != E2E_VAL_NUMERIC) {
            if (!quiet) {
                fprintf(stderr, "FAIL: --balance-pair missing/non-numeric (%s, %s)\n", k1, k2);
            }
            ok = false;
        } else {
            double denom = fmax(fmax(fabs(m1->num), fabs(m2->num)), 1e-9);
            double rel = fabs(fabs(m1->num) - fabs(m2->num)) / denom;
            if (rel > tol) {
                if (!quiet) {
                    fprintf(stderr, "FAIL: force balance rel=%.12g (%.12g vs %.12g) > %.12g\n",
                            rel, m1->num, m2->num, tol);
                }
                ok = false;
            }
        }
    }

    if (quat_keys != nullptr) {
        char kq[4][E2E_KEY_CAP];
        const char *p = quat_keys;
        bool parsed_keys = true;
        for (size_t idx = 0u; idx < 4u; idx++) {
            const char *comma = strchr(p, ',');
            if (idx < 3u && comma == nullptr) {
                parsed_keys = false;
                break;
            }
            size_t klen = comma != nullptr ? (size_t)(comma - p) : strlen(p);
            copy_bounded(kq[idx], E2E_KEY_CAP, p, klen);
            if (comma != nullptr) {
                p = comma + 1;
            }
        }
        if (!parsed_keys) {
            return false;
        }
        const E2eMetric *mq[4];
        bool all_ok = true;
        for (size_t idx = 0u; idx < 4u; idx++) {
            mq[idx] = e2e_table_find(t, kq[idx]);
            if (mq[idx] == nullptr || mq[idx]->kind != E2E_VAL_NUMERIC) {
                all_ok = false;
            }
        }
        if (!all_ok) {
            if (!quiet) {
                fprintf(stderr, "FAIL: --quat-keys missing/non-numeric '%s'\n", quat_keys);
            }
            ok = false;
        } else {
            size_t slen = mq[0]->series_len;
            bool any_series = (mq[0]->series_len > 0u || mq[1]->series_len > 0u ||
                               mq[2]->series_len > 0u || mq[3]->series_len > 0u);
            if (any_series) {
                if (slen == 0u || mq[1]->series_len != slen || mq[2]->series_len != slen || mq[3]->series_len != slen) {
                    if (!quiet) {
                        fprintf(stderr, "FAIL: --quat-keys '%s' mismatched series lengths (%zu, %zu, %zu, %zu)\n",
                                quat_keys, mq[0]->series_len, mq[1]->series_len, mq[2]->series_len, mq[3]->series_len);
                    }
                    ok = false;
                } else {
                    for (size_t r = 0u; r < slen; r++) {
                        double nrm = sqrt(mq[0]->series[r] * mq[0]->series[r] +
                                          mq[1]->series[r] * mq[1]->series[r] +
                                          mq[2]->series[r] * mq[2]->series[r] +
                                          mq[3]->series[r] * mq[3]->series[r]);
                        if (!isfinite(nrm) || fabs(nrm - 1.0) > tol) {
                            if (!quiet) {
                                fprintf(stderr, "FAIL: quat row %zu norm=%.12g (|norm-1| > %.6g)\n", r, nrm, tol);
                            }
                            ok = false;
                            break;
                        }
                    }
                }
            } else {
                double nrm = sqrt(mq[0]->num * mq[0]->num + mq[1]->num * mq[1]->num +
                                  mq[2]->num * mq[2]->num + mq[3]->num * mq[3]->num);
                if (!isfinite(nrm) || fabs(nrm - 1.0) > tol) {
                    if (!quiet) {
                        fprintf(stderr, "FAIL: quat norm=%.12g (|norm-1| > %.6g)\n", nrm, tol);
                    }
                    ok = false;
                }
            }
        }
    }

    if (energy_bound != nullptr) {
        const char *c1 = strchr(energy_bound, ':');
        const char *c2 = c1 != nullptr ? strchr(c1 + 1, ':') : nullptr;
        if (c1 == nullptr || c2 == nullptr) {
            return false;
        }
        char e0k[E2E_KEY_CAP];
        char e1k[E2E_KEY_CAP];
        double max_ratio = 0.0;
        copy_bounded(e0k, sizeof(e0k), energy_bound, (size_t)(c1 - energy_bound));
        copy_bounded(e1k, sizeof(e1k), c1 + 1, (size_t)(c2 - (c1 + 1)));
        if (!parse_double_strict(c2 + 1, &max_ratio)) {
            return false;
        }
        const E2eMetric *m0 = e2e_table_find(t, e0k);
        const E2eMetric *m1 = e2e_table_find(t, e1k);
        if (m0 == nullptr || m1 == nullptr || m0->kind != E2E_VAL_NUMERIC || m1->kind != E2E_VAL_NUMERIC) {
            if (!quiet) {
                fprintf(stderr, "FAIL: --energy-bound missing/non-numeric (%s, %s)\n", e0k, e1k);
            }
            ok = false;
        } else if (m0->num < 0.0 || m1->num < 0.0 || m1->num > m0->num * max_ratio + 1e-9) {
            if (!quiet) {
                fprintf(stderr, "FAIL: energy bound e0=%.12g e1=%.12g max_ratio=%.6g\n",
                        m0->num, m1->num, max_ratio);
            }
            ok = false;
        }
    }

    return ok;
}

static int cmd_physics(int argc, char **argv, int start_idx) {
    const char *file_path = nullptr;
    bool use_stdin = false;
    const char *momentum_key = nullptr;
    const char *newton3_pair = nullptr;
    const char *balance_pair = nullptr;
    const char *quat_keys = nullptr;
    const char *energy_bound = nullptr;
    double tol = 1e-3;

    for (int i = start_idx; i < argc; i++) {
        const char *a = argv[i];
        if (strncmp(a, "--file=", 7u) == 0) {
            file_path = a + 7;
        } else if (strcmp(a, "--stdin") == 0) {
            use_stdin = true;
        } else if (strncmp(a, "--momentum-res=", 15u) == 0) {
            momentum_key = a + 15;
        } else if (strncmp(a, "--newton3-pair=", 15u) == 0) {
            newton3_pair = a + 15;
        } else if (strncmp(a, "--balance-pair=", 15u) == 0) {
            balance_pair = a + 15;
        } else if (strncmp(a, "--quat-keys=", 12u) == 0) {
            quat_keys = a + 12;
        } else if (strncmp(a, "--energy-bound=", 15u) == 0) {
            energy_bound = a + 15;
        } else if (strncmp(a, "--tol=", 6u) == 0) {
            if (!parse_double_strict(a + 6, &tol) || tol < 0.0) {
                return 2;
            }
        } else {
            fprintf(stderr, "e2e_assert physics: unknown option '%s'\n", a);
            return 2;
        }
    }

    E2eMetricTable tbl;
    if (!load_table_from_source(file_path, use_stdin, &tbl)) {
        e2e_table_free(&tbl);
        return 1;
    }
    bool ok = eval_physics_impl(&tbl, momentum_key, newton3_pair, balance_pair, quat_keys, energy_bound, tol, false);
    e2e_table_free(&tbl);
    return ok ? 0 : 1;
}

typedef struct DocAuditResult {
    size_t total_bytes;
    size_t table_count;
    size_t table_data_rows;
    size_t empty_table_cells;
    bool   ok;
} DocAuditResult;

static bool line_is_md_separator(const char *s, size_t len) {
    size_t ts = 0u;
    size_t tl = 0u;
    trim_span(s, len, &ts, &tl);
    if (tl < 5u || s[ts] != '|') {
        return false;
    }
    bool has_dash = false;
    for (size_t i = ts; i < ts + tl; i++) {
        char c = s[i];
        if (c == '-') {
            has_dash = true;
        } else if (c != '|' && c != ':' && c != ' ') {
            return false;
        }
    }
    return has_dash;
}

static bool line_is_md_table_row(const char *s, size_t len, bool *out_has_digit, bool *out_has_empty_cell) {
    size_t ts = 0u;
    size_t tl = 0u;
    trim_span(s, len, &ts, &tl);
    if (tl < 3u || s[ts] != '|' || s[ts + tl - 1u] != '|') {
        return false;
    }
    if (line_is_md_separator(s, len)) {
        return false;
    }
    bool has_digit = false;
    bool has_empty = false;
    size_t i = ts + 1u;
    size_t end = ts + tl - 1u;
    while (i < end) {
        size_t cstart = i;
        while (i < end && s[i] != '|') {
            if (isdigit((unsigned char)s[i]) != 0) {
                has_digit = true;
            }
            i++;
        }
        size_t cts = 0u;
        size_t ctl = 0u;
        trim_span(s + cstart, i - cstart, &cts, &ctl);
        if (ctl == 0u) {
            has_empty = true;
        }
        if (i < end && s[i] == '|') {
            i++;
        }
    }
    *out_has_digit = has_digit;
    *out_has_empty_cell = has_empty;
    return true;
}

static void audit_buffer(const char *label,
                         const char *buf,
                         size_t len,
                         const char *const *forbid_ci,
                         size_t forbid_count,
                         DocAuditResult *res,
                         bool quiet) {
    res->total_bytes += len;

    // Check forbidden substrings with line numbers
    for (size_t f = 0u; f < forbid_count; f++) {
        const char *hit = find_ci_substr(buf, len, forbid_ci[f]);
        if (hit != nullptr) {
            size_t line_no = 1u;
            for (const char *p = buf; p < hit; p++) {
                if (*p == '\n') {
                    line_no++;
                }
            }
            if (!quiet) {
                fprintf(stderr, "FAIL: forbidden term '%s' found in %s:%zu\n", forbid_ci[f], label, line_no);
            }
            res->ok = false;
        }
    }

    // Markdown table scan
    size_t pos = 0u;
    bool prev_sep = false;
    while (pos < len) {
        size_t lstart = pos;
        while (pos < len && buf[pos] != '\n' && buf[pos] != '\r') {
            pos++;
        }
        size_t llen = pos - lstart;
        if (line_is_md_separator(buf + lstart, llen)) {
            res->table_count++;
            prev_sep = true;
        } else {
            bool has_digit = false;
            bool has_empty = false;
            if (line_is_md_table_row(buf + lstart, llen, &has_digit, &has_empty)) {
                if (prev_sep) {
                    if (has_digit) {
                        res->table_data_rows++;
                    }
                    if (has_empty) {
                        res->empty_table_cells++;
                    }
                }
            } else {
                prev_sep = false;
            }
        }
        if (pos < len && buf[pos] == '\r') {
            pos++;
        }
        if (pos < len && buf[pos] == '\n') {
            pos++;
        }
    }
}

static bool has_binary_asset_ext(const char *name) {
    static const char *const exts[] = {
        ".gmpack", ".epack", ".pak", ".spv", ".png", ".jpg", ".jpeg",
        ".ttf", ".otf", ".o", ".a", ".so", ".bin", ".glb", ".gltf",
        ".wav", ".ogg", ".ktx", ".dds", ".dat"
    };
    size_t nlen = strlen(name);
    for (size_t i = 0u; i < sizeof(exts) / sizeof(exts[0]); i++) {
        size_t elen = strlen(exts[i]);
        if (nlen >= elen && ascii_strcasecmp(name + (nlen - elen), exts[i]) == 0) {
            return true;
        }
    }
    return false;
}

static bool is_excluded_name(const char *name, const char *const *excludes, size_t exclude_count) {
    for (size_t i = 0u; i < exclude_count; i++) {
        if (strcmp(name, excludes[i]) == 0) {
            return true;
        }
    }
    return false;
}

static void audit_path_recursive(const char *path,
                                 const char *const *forbid_ci,
                                 size_t forbid_count,
                                 const char *const *excludes,
                                 size_t exclude_count,
                                 bool is_root_arg,
                                 char **combined_buf,
                                 size_t *combined_len,
                                 size_t *combined_cap,
                                 DocAuditResult *res,
                                 bool quiet) {
    struct stat st;
    if (lstat(path, &st) != 0) {
        return;
    }
    if (S_ISLNK(st.st_mode)) {
        return;
    }
    if (S_ISREG(st.st_mode)) {
        if (!is_root_arg && has_binary_asset_ext(path)) {
            return;
        }
        size_t flen = 0u;
        char *fbuf = slurp_file_path(path, &flen);
        if (fbuf == nullptr) {
            res->ok = false;
            return;
        }
        audit_buffer(path, fbuf, flen, forbid_ci, forbid_count, res, quiet);
        if (combined_buf != nullptr && flen > 0u) {
            if (*combined_len + flen + 2u > *combined_cap) {
                size_t nc = (*combined_cap == 0u ? 4096u : *combined_cap * 2u);
                while (nc < *combined_len + flen + 2u) {
                    nc *= 2u;
                }
                char *grown = (char *)realloc(*combined_buf, nc);
                if (grown != nullptr) {
                    *combined_buf = grown;
                    *combined_cap = nc;
                }
            }
            if (*combined_buf != nullptr && *combined_len + flen + 2u <= *combined_cap) {
                memcpy(*combined_buf + *combined_len, fbuf, flen);
                *combined_len += flen;
                (*combined_buf)[(*combined_len)++] = '\n';
                (*combined_buf)[*combined_len] = '\0';
            }
        }
        free(fbuf);
        return;
    }
    if (!S_ISDIR(st.st_mode)) {
        return;
    }
    DIR *d = opendir(path);
    if (d == nullptr) {
        return;
    }
    struct dirent *ent = nullptr;
    while ((ent = readdir(d)) != nullptr) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }
        if (is_excluded_name(ent->d_name, excludes, exclude_count)) {
            continue;
        }
        char child[2048];
        snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
        audit_path_recursive(child, forbid_ci, forbid_count, excludes, exclude_count, false,
                             combined_buf, combined_len, combined_cap, res, quiet);
    }
    closedir(d);
}

static bool is_unit_token_at(const char *s, size_t len, size_t pos) {
    static const char *const units[] = {
        "KiB", "MiB", "GiB", "MPa", "GPa", "kPa", "kHz", "ms", "us", "ns",
        "KB", "MB", "GB", "Pa", "Hz", "kN", "mm", "um", "bytes", "B", "N", "s", "x"
    };
    for (size_t u = 0u; u < sizeof(units) / sizeof(units[0]); u++) {
        size_t ulen = strlen(units[u]);
        if (pos + ulen <= len && memcmp(s + pos, units[u], ulen) == 0) {
            if (pos + ulen == len || (!isalnum((unsigned char)s[pos + ulen]) && s[pos + ulen] != '_')) {
                return true;
            }
        }
    }
    return false;
}

static bool line_has_quantitative_metric(const char *line, size_t llen, bool in_md_table_body) {
    size_t i = 0u;
    while (i < llen && (line[i] == ' ' || line[i] == '\t')) {
        i++;
    }
    if (i < llen && line[i] == '#') {
        while (i < llen && line[i] == '#') {
            i++;
        }
        while (i < llen && (line[i] == ' ' || line[i] == '\t')) {
            i++;
        }
        size_t hnum = i;
        while (hnum < llen && (isdigit((unsigned char)line[hnum]) != 0 || line[hnum] == '.')) {
            hnum++;
        }
        if (hnum > i && (hnum == llen || isspace((unsigned char)line[hnum]) != 0 ||
                         line[hnum] == ':' || line[hnum] == '-')) {
            i = hnum;
        }
    }

    if (in_md_table_body) {
        size_t ts = 0u;
        size_t tl = 0u;
        trim_span(line, llen, &ts, &tl);
        if (tl >= 3u && line[ts] == '|' && line[ts + tl - 1u] == '|') {
            size_t c = ts + 1u;
            size_t end = ts + tl - 1u;
            while (c < end) {
                size_t cstart = c;
                while (c < end && line[c] != '|') {
                    c++;
                }
                size_t cts = 0u;
                size_t ctl = 0u;
                trim_span(line + cstart, c - cstart, &cts, &ctl);
                if (ctl > 0u && ctl < E2E_STR_CAP) {
                    char cell[E2E_STR_CAP];
                    copy_bounded(cell, sizeof(cell), line + cstart + cts, ctl);
                    double dv = 0.0;
                    if (parse_double_strict(cell, &dv)) {
                        return true;
                    }
                }
                if (c < end && line[c] == '|') {
                    c++;
                }
            }
        }
    }

    for (size_t j = i; j < llen; ) {
        if (isdigit((unsigned char)line[j]) == 0) {
            j++;
            continue;
        }
        if (j > i && (isalpha((unsigned char)line[j - 1u]) != 0 || line[j - 1u] == '_')) {
            while (j < llen && (isdigit((unsigned char)line[j]) != 0 || line[j] == '.')) {
                j++;
            }
            continue;
        }
        while (j < llen && isdigit((unsigned char)line[j]) != 0) {
            j++;
        }
        bool has_dot_digits = false;
        if (j + 1u < llen && line[j] == '.' && isdigit((unsigned char)line[j + 1u]) != 0) {
            has_dot_digits = true;
            j++;
            while (j < llen && isdigit((unsigned char)line[j]) != 0) {
                j++;
            }
        }
        bool has_exp = false;
        if (j + 1u < llen && (line[j] == 'e' || line[j] == 'E')) {
            size_t ep = j + 1u;
            if (ep < llen && (line[ep] == '+' || line[ep] == '-')) {
                ep++;
            }
            if (ep < llen && isdigit((unsigned char)line[ep]) != 0) {
                has_exp = true;
                j = ep;
                while (j < llen && isdigit((unsigned char)line[j]) != 0) {
                    j++;
                }
            }
        }
        size_t after_num = j;
        if (after_num < llen && line[after_num] == ' ') {
            after_num++;
        }
        bool has_pct = (after_num < llen && line[after_num] == '%');
        bool has_unit = is_unit_token_at(line, llen, after_num);
        if (has_dot_digits || has_exp || has_pct || has_unit) {
            return true;
        }
    }
    return false;
}

static bool window_has_quantitative_evidence(const char *buf, size_t len, size_t wstart, size_t wend) {
    size_t pos = 0u;
    bool prev_sep = false;
    while (pos < len) {
        size_t lstart = pos;
        while (pos < len && buf[pos] != '\n' && buf[pos] != '\r') {
            pos++;
        }
        size_t llen = pos - lstart;
        size_t lend = lstart + llen;
        bool in_table_body = false;
        if (line_is_md_separator(buf + lstart, llen)) {
            prev_sep = true;
        } else {
            bool dummy_d = false;
            bool dummy_e = false;
            if (line_is_md_table_row(buf + lstart, llen, &dummy_d, &dummy_e)) {
                in_table_body = prev_sep;
            } else {
                prev_sep = false;
            }
        }
        if (lend > wstart && lstart < wend) {
            if (line_has_quantitative_metric(buf + lstart, llen, in_table_body)) {
                return true;
            }
        }
        if (lstart >= wend) {
            break;
        }
        if (pos < len && buf[pos] == '\r') {
            pos++;
        }
        if (pos < len && buf[pos] == '\n') {
            pos++;
        }
    }
    return false;
}

static bool check_doc_constraints(const char *combined,
                                  size_t combined_len,
                                  const DocAuditResult *res,
                                  size_t min_bytes,
                                  const char *const *req_terms,
                                  size_t req_count,
                                  size_t min_tables,
                                  size_t min_table_rows,
                                  bool reject_empty_cells,
                                  const char *numeric_near,
                                  bool quiet) {
    bool ok = res->ok;
    if (res->total_bytes < min_bytes) {
        if (!quiet) {
            fprintf(stderr, "FAIL: doc-audit total_bytes=%zu < min_bytes=%zu\n", res->total_bytes, min_bytes);
        }
        ok = false;
    }
    for (size_t i = 0u; i < req_count; i++) {
        if (combined == nullptr || find_ci_substr(combined, combined_len, req_terms[i]) == nullptr) {
            if (!quiet) {
                fprintf(stderr, "FAIL: doc-audit missing required term '%s'\n", req_terms[i]);
            }
            ok = false;
        }
    }
    if (res->table_count < min_tables) {
        if (!quiet) {
            fprintf(stderr, "FAIL: doc-audit tables=%zu < min_tables=%zu\n", res->table_count, min_tables);
        }
        ok = false;
    }
    if (res->table_data_rows < min_table_rows) {
        if (!quiet) {
            fprintf(stderr, "FAIL: doc-audit table_rows=%zu < min_table_rows=%zu\n", res->table_data_rows, min_table_rows);
        }
        ok = false;
    }
    if (reject_empty_cells && res->empty_table_cells > 0u) {
        if (!quiet) {
            fprintf(stderr, "FAIL: doc-audit detected %zu empty Markdown table cell(s)\n", res->empty_table_cells);
        }
        ok = false;
    }
    if (numeric_near != nullptr && combined != nullptr) {
        size_t term_len = strlen(numeric_near);
        size_t search_pos = 0u;
        bool found_term = false;
        bool found_evidence = false;
        while (search_pos < combined_len) {
            const char *hit = find_ci_substr(combined + search_pos, combined_len - search_pos, numeric_near);
            if (hit == nullptr) {
                break;
            }
            found_term = true;
            size_t offset = (size_t)(hit - combined);
            size_t wstart = offset > 300u ? offset - 300u : 0u;
            size_t wend = (offset + 1000u < combined_len) ? offset + 1000u : combined_len;
            if (window_has_quantitative_evidence(combined, combined_len, wstart, wend)) {
                found_evidence = true;
                break;
            }
            search_pos = offset + (term_len > 0u ? term_len : 1u);
        }
        if (!found_term) {
            if (!quiet) {
                fprintf(stderr, "FAIL: doc-audit missing --require-numeric-near term '%s'\n", numeric_near);
            }
            ok = false;
        } else if (!found_evidence) {
            if (!quiet) {
                fprintf(stderr, "FAIL: doc-audit no quantitative numeric evidence near '%s'\n", numeric_near);
            }
            ok = false;
        }
    }
    return ok;
}

static int cmd_doc_audit(int argc, char **argv, int start_idx) {
    const char *docs[128];
    size_t doc_count = 0u;
    const char *req_terms[64];
    size_t req_count = 0u;
    const char *forbid_ci[64];
    size_t forbid_count = 0u;
    const char *excludes[64];
    size_t exclude_count = 0u;
    size_t min_bytes = 0u;
    size_t min_tables = 0u;
    size_t min_table_rows = 0u;
    bool reject_empty_cells = false;
    bool allow_missing = false;
    const char *numeric_near = nullptr;

    for (int i = start_idx; i < argc; i++) {
        const char *a = argv[i];
        if (strncmp(a, "--doc=", 6u) == 0 && doc_count < 128u) {
            docs[doc_count++] = a + 6;
        } else if (strncmp(a, "--min-bytes=", 12u) == 0) {
            if (!parse_size_strict(a + 12, &min_bytes)) {
                fprintf(stderr, "e2e_assert doc-audit: invalid --min-bytes '%s'\n", a + 12);
                return 2;
            }
        } else if (strncmp(a, "--require-term=", 15u) == 0 && req_count < 64u) {
            req_terms[req_count++] = a + 15;
        } else if (strncmp(a, "--forbid-ci=", 12u) == 0 && forbid_count < 64u) {
            forbid_ci[forbid_count++] = a + 12;
        } else if (strncmp(a, "--exclude=", 10u) == 0 && exclude_count < 64u) {
            excludes[exclude_count++] = a + 10;
        } else if (strncmp(a, "--min-tables=", 13u) == 0) {
            if (!parse_size_strict(a + 13, &min_tables)) {
                fprintf(stderr, "e2e_assert doc-audit: invalid --min-tables '%s'\n", a + 13);
                return 2;
            }
        } else if (strncmp(a, "--min-table-rows=", 17u) == 0) {
            if (!parse_size_strict(a + 17, &min_table_rows)) {
                fprintf(stderr, "e2e_assert doc-audit: invalid --min-table-rows '%s'\n", a + 17);
                return 2;
            }
        } else if (strcmp(a, "--reject-empty-cells") == 0) {
            reject_empty_cells = true;
        } else if (strcmp(a, "--allow-missing") == 0) {
            allow_missing = true;
        } else if (strncmp(a, "--require-numeric-near=", 23u) == 0) {
            numeric_near = a + 23;
        } else {
            fprintf(stderr, "e2e_assert doc-audit: unknown option '%s'\n", a);
            return 2;
        }
    }

    if (doc_count == 0u) {
        fprintf(stderr, "e2e_assert doc-audit: at least one --doc=<path> is required\n");
        return 2;
    }

    DocAuditResult res = {.ok = true};
    char *combined = nullptr;
    size_t combined_len = 0u;
    size_t combined_cap = 0u;

    for (size_t d = 0u; d < doc_count; d++) {
        struct stat st;
        if (stat(docs[d], &st) != 0) {
            if (!allow_missing) {
                fprintf(stderr, "FAIL: doc-audit path missing: '%s'\n", docs[d]);
                res.ok = false;
            }
            continue;
        }
        audit_path_recursive(docs[d], forbid_ci, forbid_count, excludes, exclude_count, true,
                             &combined, &combined_len, &combined_cap, &res, false);
    }

    bool ok = check_doc_constraints(combined, combined_len, &res,
                                    min_bytes, req_terms, req_count,
                                    min_tables, min_table_rows,
                                    reject_empty_cells, numeric_near, false);
    free(combined);
    return ok ? 0 : 1;
}

// --- 12 Built-in --self-test Unit Tests ---

static bool st_c23_invariants(void) {
    static_assert(__STDC_VERSION__ >= 202311L, "C23 standard required");
    static_assert(sizeof(bool) == 1u, "bool must be 1 byte");
    void *p = nullptr;
    bool b = true;
    return p == nullptr && b == true && !false;
}

static bool st_parse_json_nested(void) {
    const char *txt =
        "[Init] warming up\n"
        "{\"solver\":\"mla\",\"metrics\":{\"vram_bytes\":4096,\"l2_error\":1.5e-2},\"ok\":true}\n";
    E2eMetricTable t;
    e2e_table_init(&t);
    e2e_table_parse(&t, txt, strlen(txt));
    const E2eMetric *m_full = e2e_table_find(&t, "metrics.vram_bytes");
    const E2eMetric *m_leaf = e2e_table_find(&t, "l2_error");
    const E2eMetric *m_str = e2e_table_find(&t, "solver");
    const E2eMetric *m_ok = e2e_table_find(&t, "ok");
    bool pass = (m_full != nullptr && m_full->kind == E2E_VAL_NUMERIC && fabs(m_full->num - 4096.0) < 1e-9 &&
                 m_leaf != nullptr && m_leaf->kind == E2E_VAL_NUMERIC && fabs(m_leaf->num - 0.015) < 1e-9 &&
                 m_str != nullptr && strcmp(m_str->str, "mla") == 0 &&
                 m_ok != nullptr && fabs(m_ok->num - 1.0) < 1e-9 &&
                 t.nonfinite_count == 0u);
    e2e_table_free(&t);
    return pass;
}

static bool st_parse_kv_mixed(void) {
    const char *txt = "[Bench] bodies=500 ms_per_step=1.25 momentum_residual: -2.0e-5 grid=2x2x2\n";
    E2eMetricTable t;
    e2e_table_init(&t);
    e2e_table_parse(&t, txt, strlen(txt));
    const E2eMetric *mb = e2e_table_find(&t, "bodies");
    const E2eMetric *mm = e2e_table_find(&t, "ms_per_step");
    const E2eMetric *mr = e2e_table_find(&t, "momentum_residual");
    const E2eMetric *mg = e2e_table_find(&t, "grid");
    bool pass = (mb != nullptr && fabs(mb->num - 500.0) < 1e-9 &&
                 mm != nullptr && fabs(mm->num - 1.25) < 1e-9 &&
                 mr != nullptr && fabs(mr->num + 2.0e-5) < 1e-12 &&
                 mg != nullptr && mg->kind == E2E_VAL_STRING && strcmp(mg->str, "2x2x2") == 0);
    e2e_table_free(&t);
    return pass;
}

static bool st_parse_csv_series(void) {
    const char *csv =
        "step,sigma_yy,crack_frac\n"
        "0,1.0e6,0.0\n"
        "10,2.5e6,0.01\n"
        "20,4.0e6,0.05\n"
        "30,3.1e6,0.12\n";
    E2eMetricTable t;
    e2e_table_init(&t);
    e2e_table_parse(&t, csv, strlen(csv));
    const E2eMetric *ms = e2e_table_find(&t, "sigma_yy");
    const E2eMetric *mc = e2e_table_find(&t, "crack_frac");
    bool pass = (ms != nullptr && ms->series_len == 4u && fabs(ms->series[2] - 4.0e6) < 1e-3 &&
                 mc != nullptr && mc->series_len == 4u && fabs(mc->num - 0.12) < 1e-9);
    e2e_table_free(&t);
    return pass;
}

static bool st_reject_nan_inf(void) {
    const char *cases[3] = {
        "{\"vram_bytes\": 1024, \"energy\": NaN}\n",
        "bodies=500 energy=-inf\n",
        "step,energy\n1,10.0\n2,-nan\n"
    };
    for (size_t i = 0u; i < 3u; i++) {
        E2eMetricTable t;
        e2e_table_init(&t);
        e2e_table_parse(&t, cases[i], strlen(cases[i]));
        bool rejected = !eval_check_rules(&t, true, nullptr, 0u, true);
        bool count_ok = (t.nonfinite_count > 0u);
        e2e_table_free(&t);
        if (!rejected || !count_ok) {
            return false;
        }
    }
    return true;
}

static bool st_numeric_bounds(void) {
    const char *txt = "a=10.0 b=0.25001 tag=weak\n";
    E2eMetricTable t;
    e2e_table_init(&t);
    e2e_table_parse(&t, txt, strlen(txt));
    CheckRule pass_rules[6] = {
        {.op = OP_GE, .key = "a", .val = 10.0},
        {.op = OP_LE, .key = "a", .val = 10.0},
        {.op = OP_GT, .key = "a", .val = 9.9},
        {.op = OP_LT, .key = "a", .val = 10.1},
        {.op = OP_APPROX, .key = "b", .val = 0.25, .tol = 1e-4},
        {.op = OP_STR_EQ, .key = "tag", .expected = "weak"},
    };
    CheckRule fail_rule = {.op = OP_GT, .key = "a", .val = 10.0};
    bool p1 = eval_check_rules(&t, true, pass_rules, 6u, true);
    bool p2 = !eval_check_rules(&t, true, &fail_rule, 1u, true);
    e2e_table_free(&t);
    return p1 && p2;
}

static bool st_l2_scalar_and_series(void) {
    const char *ref_s = "step,s\n1,10.0\n2,20.0\na=100.0 b=200.0\n";
    const char *cand_ok = "step,s\n1,10.2\n2,19.8\na=101.0 b=199.0\n";
    const char *cand_bad = "step,s\n1,15.0\n2,25.0\na=120.0 b=220.0\n";
    E2eMetricTable r, c1, c2;
    e2e_table_init(&r);
    e2e_table_init(&c1);
    e2e_table_init(&c2);
    e2e_table_parse(&r, ref_s, strlen(ref_s));
    e2e_table_parse(&c1, cand_ok, strlen(cand_ok));
    e2e_table_parse(&c2, cand_bad, strlen(cand_bad));

    bool ok1 = eval_compare_impl(&r, &c1, "a,b", "s", true, 0.02, false, 0.0,
                                 nullptr, false, 0.0, nullptr, false, 0.0, nullptr, 0u, nullptr, 0u, true);
    bool ok2 = !eval_compare_impl(&r, &c2, "a,b", "s", true, 0.02, false, 0.0,
                                  nullptr, false, 0.0, nullptr, false, 0.0, nullptr, 0u, nullptr, 0u, true);
    e2e_table_free(&r);
    e2e_table_free(&c1);
    e2e_table_free(&c2);
    return ok1 && ok2;
}

static bool st_vram_and_speedup(void) {
    const char *ref_s = "vram_bytes=1000000 ms_per_step=10.0\n";
    const char *cand_ok = "vram_bytes=450000 ms_per_step=5.0\n";
    const char *cand_bad = "vram_bytes=900000 ms_per_step=9.5\n";
    E2eMetricTable r, c1, c2;
    e2e_table_init(&r);
    e2e_table_init(&c1);
    e2e_table_init(&c2);
    e2e_table_parse(&r, ref_s, strlen(ref_s));
    e2e_table_parse(&c1, cand_ok, strlen(cand_ok));
    e2e_table_parse(&c2, cand_bad, strlen(cand_bad));

    bool ok1 = eval_compare_impl(&r, &c1, nullptr, nullptr, false, 0.0, false, 0.0,
                                 "vram_bytes", true, 0.50, "ms_per_step", true, 1.5, nullptr, 0u, nullptr, 0u, true);
    bool ok2 = !eval_compare_impl(&r, &c2, nullptr, nullptr, false, 0.0, false, 0.0,
                                  "vram_bytes", true, 0.50, "ms_per_step", true, 1.5, nullptr, 0u, nullptr, 0u, true);
    e2e_table_free(&r);
    e2e_table_free(&c1);
    e2e_table_free(&c2);
    return ok1 && ok2;
}

static bool st_physics_newton3_and_quat(void) {
    const char *ok_s =
        "F12=-12.5 F21=12.5001 momentum_residual=1e-5 "
        "qx=0.0 qy=0.70710678 qz=0.0 qw=0.70710678\n";
    const char *bad_s =
        "F12=-12.5 F21=10.0 momentum_residual=0.2 "
        "qx=0.0 qy=2.0 qz=0.0 qw=0.0\n";
    E2eMetricTable t1, t2;
    e2e_table_init(&t1);
    e2e_table_init(&t2);
    e2e_table_parse(&t1, ok_s, strlen(ok_s));
    e2e_table_parse(&t2, bad_s, strlen(bad_s));
    bool ok1 = eval_physics_impl(&t1, "momentum_residual", "F12:F21", nullptr, "qx,qy,qz,qw", nullptr, 1e-3, true);
    bool ok2 = !eval_physics_impl(&t2, "momentum_residual", "F12:F21", nullptr, "qx,qy,qz,qw", nullptr, 1e-3, true);
    e2e_table_free(&t1);
    e2e_table_free(&t2);
    return ok1 && ok2;
}

static bool st_energy_bound_and_order(void) {
    const char *weak_s = "peak_stress_pa=15.0e6 e0=100.0 e1=98.0\n";
    const char *pow_s = "peak_stress_pa=45.0e6 e0=100.0 e1=102.0\n";
    E2eMetricTable tw, tp;
    e2e_table_init(&tw);
    e2e_table_init(&tp);
    e2e_table_parse(&tw, weak_s, strlen(weak_s));
    e2e_table_parse(&tp, pow_s, strlen(pow_s));
    OrderRule ord = {.key = "peak_stress_pa", .op = "gt"};
    bool p1 = eval_physics_impl(&tw, nullptr, nullptr, nullptr, nullptr, "e0:e1:1.05", 1e-3, true);
    bool p2 = eval_compare_impl(&tw, &tp, nullptr, nullptr, false, 0.0, false, 0.0,
                                nullptr, false, 0.0, nullptr, false, 0.0, &ord, 1u, nullptr, 0u, true);
    e2e_table_free(&tw);
    e2e_table_free(&tp);
    return p1 && p2;
}

static bool st_malformed_empty_input(void) {
    const char *m1 = "";
    const char *m2 = "{\"a\":";
    const char m3[8] = {'\x01', '\x7f', '\xff', '{', '"', '\x00', 'x', '\n'};
    E2eMetricTable t;

    e2e_table_init(&t);
    e2e_table_parse(&t, m1, 0u);
    bool f1 = !eval_check_rules(&t, true, nullptr, 0u, true);
    e2e_table_free(&t);

    e2e_table_init(&t);
    e2e_table_parse(&t, m2, strlen(m2));
    bool f2 = !eval_check_rules(&t, true, nullptr, 0u, true);
    e2e_table_free(&t);

    e2e_table_init(&t);
    e2e_table_parse(&t, m3, sizeof(m3));
    bool f3 = !eval_check_rules(&t, true, nullptr, 0u, true);
    e2e_table_free(&t);

    return f1 && f2 && f3;
}

static bool st_doc_audit(void) {
    const char *doc_ok =
        "# DeepSeek Physics Lab Notebook\n"
        "Uses MLA, NSA, DSA, Engram, FP32 accumulation.\n"
        "| Solver | VRAM | ms/step |\n"
        "|---|---|---|\n"
        "| exact | 11.39 | 2.10 |\n"
        "| mla_quant | 4.20 | 0.95 |\n"
        "Failed hypothesis: naive 4-bit truncation increased L2 error to 0.42.\n";
    char ban_word[6] = {'c', 'h', 'e', 'r', 'i', '\0'};
    const char *forbid[2] = {"TODO", ban_word};
    const char *req[3] = {"MLA", "NSA", "Engram"};

    DocAuditResult res1 = {.ok = true};
    audit_buffer("mem_ok", doc_ok, strlen(doc_ok), forbid, 2u, &res1, true);
    bool pass1 = check_doc_constraints(doc_ok, strlen(doc_ok), &res1, 50u, req, 3u, 1u, 2u, true, "Failed", true);

    char doc_bad[256];
    snprintf(doc_bad, sizeof(doc_bad), "# Bad\n| A | B |\n|---|---|\n| 1 |  |\nTODO %s\n", ban_word);
    DocAuditResult res2 = {.ok = true};
    audit_buffer("mem_bad", doc_bad, strlen(doc_bad), forbid, 2u, &res2, true);
    bool pass2 = !check_doc_constraints(doc_bad, strlen(doc_bad), &res2, 10u, req, 3u, 1u, 1u, true, nullptr, true);

    return pass1 && pass2;
}

static bool st_truncated_json_no_partial_commit(void) {
    const char *cases[4] = {
        "{\"a\": [1, 2,",
        "{\"vram_bytes\": 100, \"energy\": ",
        "[{\"x\": 1}, {\"x\": ",
        "{\"outer\": {\"inner\": 1}, \"broken\": "
    };
    for (size_t i = 0u; i < 4u; i++) {
        E2eMetricTable t;
        e2e_table_init(&t);
        e2e_table_parse(&t, cases[i], strlen(cases[i]));
        bool ok = (t.count == 0u && t.numeric_count == 0u &&
                   !eval_check_rules(&t, true, nullptr, 0u, true));
        e2e_table_free(&t);
        if (!ok) {
            return false;
        }
    }
    const char *mixed = "{\"ok\": 1} {\"bad\": [1,";
    E2eMetricTable t2;
    e2e_table_init(&t2);
    e2e_table_parse(&t2, mixed, strlen(mixed));
    bool ok2 = (e2e_table_find(&t2, "ok") != nullptr &&
                e2e_table_find(&t2, "bad") == nullptr &&
                t2.numeric_count == 1u);
    e2e_table_free(&t2);
    return ok2;
}

static bool st_padded_nonfinite_json_strings(void) {
    const char *cases[2] = {
        "{\"a\": \"  NaN  \", \"b\": 1}\n",
        "{\"a\": \" -inf \", \"b\": \"\\t+Infinity\\n\"}\n"
    };
    for (size_t i = 0u; i < 2u; i++) {
        E2eMetricTable t;
        e2e_table_init(&t);
        e2e_table_parse(&t, cases[i], strlen(cases[i]));
        bool rejected = !eval_check_rules(&t, true, nullptr, 0u, true);
        bool count_ok = (t.nonfinite_count > 0u);
        e2e_table_free(&t);
        if (!rejected || !count_ok) {
            return false;
        }
    }
    return true;
}

static bool st_overflow_size_threshold_rejected(void) {
    size_t out = 0u;
    if (parse_size_strict("1e30", &out)) {
        return false;
    }
    if (parse_size_strict("-1", &out)) {
        return false;
    }
    if (parse_size_strict("10.5", &out)) {
        return false;
    }
    if (parse_size_strict("99999999999999999999999999999", &out)) {
        return false;
    }
    return parse_size_strict("4096", &out) && out == 4096u;
}

static bool st_mixed_json_kv_csv_quoted_eq(void) {
    const char *txt =
        "{\"a\":1} {\"b\":2}\n"
        "[{\"x\":1},{\"x\":2}]\n"
        "[Bench] step=10 {\"vram_bytes\":4096} gpu_ns_step=5000\n"
        "[Log] {bad_json} c=42\n"
        "(k_paren=1024, ms_per_step = 1.25, rate:500)\n"
        "csv_step,csv_sigma,csv_note\r\n"
        "1,1.0,\"x=1\"\r\n"
        "2,2.0,\"y=2\"\r\n";
    E2eMetricTable t;
    e2e_table_init(&t);
    e2e_table_parse(&t, txt, strlen(txt));

    const E2eMetric *ma = e2e_table_find(&t, "a");
    const E2eMetric *mb = e2e_table_find(&t, "b");
    const E2eMetric *mx = e2e_table_find(&t, "x");
    const E2eMetric *mstep = e2e_table_find(&t, "step");
    const E2eMetric *mvram = e2e_table_find(&t, "vram_bytes");
    const E2eMetric *mgpu = e2e_table_find(&t, "gpu_ns_step");
    const E2eMetric *mc = e2e_table_find(&t, "c");
    const E2eMetric *mkp = e2e_table_find(&t, "k_paren");
    const E2eMetric *mms = e2e_table_find(&t, "ms_per_step");
    const E2eMetric *mr = e2e_table_find(&t, "rate");
    const E2eMetric *mcs = e2e_table_find(&t, "csv_sigma");
    const E2eMetric *m_bad_x = e2e_table_find(&t, "y");

    bool ok = (ma != nullptr && fabs(ma->num - 1.0) < 1e-9 &&
               mb != nullptr && fabs(mb->num - 2.0) < 1e-9 &&
               mx != nullptr && mx->series_len == 2u && fabs(mx->series[0] - 1.0) < 1e-9 && fabs(mx->series[1] - 2.0) < 1e-9 &&
               mstep != nullptr && fabs(mstep->num - 10.0) < 1e-9 &&
               mvram != nullptr && fabs(mvram->num - 4096.0) < 1e-9 &&
               mgpu != nullptr && fabs(mgpu->num - 5000.0) < 1e-9 &&
               mc != nullptr && fabs(mc->num - 42.0) < 1e-9 &&
               mkp != nullptr && fabs(mkp->num - 1024.0) < 1e-9 &&
               mms != nullptr && fabs(mms->num - 1.25) < 1e-9 &&
               mr != nullptr && fabs(mr->num - 500.0) < 1e-9 &&
               mcs != nullptr && mcs->series_len == 2u && fabs(mcs->series[1] - 2.0) < 1e-9 &&
               m_bad_x == nullptr);
    e2e_table_free(&t);
    if (!ok) {
        return false;
    }

    // Verify JSON nesting depth > 8 (e.g. 20 levels) succeeds
    char deep[512];
    size_t w = 0u;
    for (int d = 0; d < 20; d++) {
        w += (size_t)snprintf(deep + w, sizeof(deep) - w, "{\"n\":");
    }
    w += (size_t)snprintf(deep + w, sizeof(deep) - w, "7");
    for (int d = 0; d < 20; d++) {
        deep[w++] = '}';
    }
    deep[w] = '\0';
    E2eMetricTable td;
    e2e_table_init(&td);
    e2e_table_parse(&td, deep, w);
    const E2eMetric *mn = e2e_table_find(&td, "n");
    bool ok_deep = (mn != nullptr && mn->kind == E2E_VAL_NUMERIC && fabs(mn->num - 7.0) < 1e-9);
    e2e_table_free(&td);
    return ok_deep;
}

static bool st_quat_series_mismatch_and_key_gt(void) {
    const char *q_bad = "qx=0 qy=0 qz=0 qw=5.0\nqx=0 qy=0 qz=0 qw=1.0\nqx=0\n";
    E2eMetricTable tq;
    e2e_table_init(&tq);
    e2e_table_parse(&tq, q_bad, strlen(q_bad));
    bool q_rejected = !eval_physics_impl(&tq, nullptr, nullptr, nullptr, "qx,qy,qz,qw", nullptr, 1e-3, true);
    e2e_table_free(&tq);
    if (!q_rejected) {
        return false;
    }

    const char *k_ok = "itz_stone_debond_frac=0.45 binder_damage_frac=0.10\n";
    const char *k_miss = "itz_stone_debond_frac=0.45\n";
    const char *k_fail = "itz_stone_debond_frac=0.05 binder_damage_frac=0.10\n";
    CheckRule rule = {.op = OP_KEY_GT, .key = "itz_stone_debond_frac", .key2 = "binder_damage_frac"};

    E2eMetricTable t1, t2, t3;
    e2e_table_init(&t1);
    e2e_table_init(&t2);
    e2e_table_init(&t3);
    e2e_table_parse(&t1, k_ok, strlen(k_ok));
    e2e_table_parse(&t2, k_miss, strlen(k_miss));
    e2e_table_parse(&t3, k_fail, strlen(k_fail));
    bool p1 = eval_check_rules(&t1, true, &rule, 1u, true);
    bool p2 = !eval_check_rules(&t2, true, &rule, 1u, true);
    bool p3 = !eval_check_rules(&t3, true, &rule, 1u, true);
    e2e_table_free(&t1);
    e2e_table_free(&t2);
    e2e_table_free(&t3);
    return p1 && p2 && p3;
}

static bool st_doc_audit_heading_numeric_near(void) {
    const char *bad_heading_only =
        "## 4. Failed Hypotheses\n"
        "We tried FP32 and Level 0 in 2026 and they failed without numbers.\n";
    DocAuditResult r1 = {.ok = true};
    audit_buffer("bad_hdr", bad_heading_only, strlen(bad_heading_only), nullptr, 0u, &r1, true);
    bool rej1 = !check_doc_constraints(bad_heading_only, strlen(bad_heading_only), &r1,
                                       0u, nullptr, 0u, 0u, 0u, false, "Failed", true);

    const char *later_section_ok =
        "- [4. Failed Hypotheses](#4-failed)\n"
        "## 4. Failed Hypotheses\n"
        "Overview without numbers.\n\n"
        "### 4.1 Failed FP8 Quantization\n"
        "Measured L2 error rose to 0.38 (12 ms/step).\n";
    DocAuditResult r2 = {.ok = true};
    audit_buffer("later_ok", later_section_ok, strlen(later_section_ok), nullptr, 0u, &r2, true);
    bool acc2 = check_doc_constraints(later_section_ok, strlen(later_section_ok), &r2,
                                      0u, nullptr, 0u, 0u, 0u, false, "Failed", true);
    return rej1 && acc2;
}

static int cmd_self_test(void) {
    typedef struct SelfTestCase {
        const char *name;
        bool (*fn)(void);
    } SelfTestCase;

    static constexpr size_t ST_COUNT = 18u;
    const SelfTestCase tests[18] = {
        {"st_c23_invariants", st_c23_invariants},
        {"st_parse_json_nested", st_parse_json_nested},
        {"st_parse_kv_mixed", st_parse_kv_mixed},
        {"st_parse_csv_series", st_parse_csv_series},
        {"st_reject_nan_inf", st_reject_nan_inf},
        {"st_numeric_bounds", st_numeric_bounds},
        {"st_l2_scalar_and_series", st_l2_scalar_and_series},
        {"st_vram_and_speedup", st_vram_and_speedup},
        {"st_physics_newton3_and_quat", st_physics_newton3_and_quat},
        {"st_energy_bound_and_order", st_energy_bound_and_order},
        {"st_malformed_empty_input", st_malformed_empty_input},
        {"st_doc_audit", st_doc_audit},
        {"st_truncated_json_no_partial_commit", st_truncated_json_no_partial_commit},
        {"st_padded_nonfinite_json_strings", st_padded_nonfinite_json_strings},
        {"st_overflow_size_threshold_rejected", st_overflow_size_threshold_rejected},
        {"st_mixed_json_kv_csv_quoted_eq", st_mixed_json_kv_csv_quoted_eq},
        {"st_quat_series_mismatch_and_key_gt", st_quat_series_mismatch_and_key_gt},
        {"st_doc_audit_heading_numeric_near", st_doc_audit_heading_numeric_near},
    };

    size_t passed = 0u;
    for (size_t i = 0u; i < ST_COUNT; i++) {
        bool ok = tests[i].fn();
        printf("[%s] %zu/%zu %s\n", ok ? "PASS" : "FAIL", i + 1u, ST_COUNT, tests[i].name);
        if (ok) {
            passed++;
        }
    }
    printf("e2e_assert self-test: %zu/%zu passed\n", passed, ST_COUNT);
    return (passed == ST_COUNT) ? 0 : 1;
}

static void print_usage(void) {
    printf(
        "Usage: e2e_assert <subcommand> [options]\n"
        "Subcommands:\n"
        "  --self-test             Run 18 built-in C23 unit tests\n"
        "  check                   Check metric bounds & finiteness (--file=|--stdin)\n"
        "  compare                 Compare candidate vs reference (--ref= --cand=)\n"
        "  physics                 Check physics invariants (Newton3, momentum, quat, energy)\n"
        "  doc-audit               Audit Markdown docs/trees for terms, tables & bans\n");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const char *sub = argv[1];
    if (strcmp(sub, "--help") == 0 || strcmp(sub, "-h") == 0) {
        print_usage();
        return 0;
    }
    if (strcmp(sub, "--self-test") == 0) {
        return cmd_self_test();
    }
    if (strcmp(sub, "check") == 0) {
        return cmd_check(argc, argv, 2);
    }
    if (strcmp(sub, "compare") == 0) {
        return cmd_compare(argc, argv, 2);
    }
    if (strcmp(sub, "physics") == 0) {
        return cmd_physics(argc, argv, 2);
    }
    if (strcmp(sub, "doc-audit") == 0) {
        return cmd_doc_audit(argc, argv, 2);
    }
    if (strncmp(sub, "--file=", 7u) == 0 || strcmp(sub, "--stdin") == 0) {
        return cmd_check(argc, argv, 1);
    }
    fprintf(stderr, "e2e_assert: unknown subcommand '%s'\n", sub);
    return 2;
}
