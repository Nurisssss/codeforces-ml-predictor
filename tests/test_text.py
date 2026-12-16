import math

from cfpredict.text import max_constraint_log10, normalize, parse_statement


def test_header_is_parsed(sample_statement):
    st = parse_statement(sample_statement)
    assert st.index == "C"
    assert st.title == "Sample Problem"
    assert st.time_limit_s == 2.0
    assert st.memory_mb == 256


def test_sections_are_split_in_order(sample_statement):
    st = parse_statement(sample_statement)
    # "Note that ..." inside the legend must not start the Note section
    assert "Note that the array may be empty" in st.legend
    assert st.input_spec.startswith("The first line contains n")
    assert st.output_spec.startswith("Print the answer")
    assert st.examples.startswith("Input 3 1 2 3")
    assert st.note.startswith("In the first test case")
    assert not st.interactive


def test_examples_are_not_in_body(sample_statement):
    assert "Input 3 1 2 3" not in parse_statement(sample_statement).body


def test_interactive_problem():
    raw = ("D. Guess time limit per test 1 second memory limit per test 256 megabytes "
           "input standard input output standard output Guess the number. "
           "Interaction Print a query. Output nothing else.")
    assert parse_statement(raw).interactive


def test_statement_without_header_has_unknown_limits():
    st = parse_statement("You are given a tree with n vertices. Input The first line ...")
    assert st.index == ""
    assert math.isnan(st.time_limit_s) and math.isnan(st.memory_mb)
    assert st.legend.startswith("You are given a tree")


def test_garbage_does_not_raise():
    assert parse_statement("").body == ""
    assert parse_statement(None).body == ""


def test_normalize_strips_latex_delimiters():
    assert normalize("  $$$n$$$   is  \n big ") == "n is big"


def test_max_constraint():
    assert max_constraint_log10(r"1 \le n \le 2 \cdot 10^5") == math.log10(2) + 5
    assert max_constraint_log10("a_i <= 10^{18}") == 18
    assert max_constraint_log10("no bounds here") == 0


def test_user_math_is_normalized_like_scraped_statements():
    from cfpredict.text import count_formulas, normalize_user_text

    for typed in ["1 ≤ n ≤ 2e5", "n <= 2*10^5", "n ≤ 2·10^5", "$1 \\le n \\le 2 \\cdot 10^5$"]:
        assert round(max_constraint_log10(normalize_user_text(typed)), 2) == 5.3, typed
    assert "$" not in normalize_user_text("$n$ and $$$m$$$")
    assert count_formulas("$n$ and $m$") == 2
    assert count_formulas("$$$n$$$ and $$$m$$$") == 2
