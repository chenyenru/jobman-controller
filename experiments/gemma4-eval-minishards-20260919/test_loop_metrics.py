from loop_metrics import exact_loop, ngram_repeat_rate, tail_compression, first_numeric_match, outcome

PREFIX = list(range(1000, 1200))


def test_no_loop_on_distinct_tokens():
  assert exact_loop(list(range(5000)))['looped'] is False


def test_single_token_loop():
  r = exact_loop(PREFIX + [7] * 100)
  assert r['looped'] and r['period'] == 1 and r['onset'] == len(PREFIX) and r['loop_tokens'] == 100


def test_paragraph_loop_with_partial_period_onset():
  unit = list(range(50, 90))              # 40-token paragraph
  seq = PREFIX + unit[25:] + unit * 5     # loop starts mid-paragraph
  r = exact_loop(seq)
  assert r['looped'] and r['period'] == 40
  assert r['onset'] == len(PREFIX)        # backward extension finds the mid-period start
  assert r['loop_tokens'] == 15 + 200


def test_short_repeated_tail_is_not_a_loop():
  assert exact_loop(PREFIX + [9, 9, 9])['looped'] is False


def test_needs_three_repeats():
  unit = list(range(50, 150))
  assert exact_loop(PREFIX + unit * 2)['looped'] is False
  assert exact_loop(PREFIX + unit * 3)['looped'] is True


def test_ngram_rate_and_compression_separate_loops_from_text():
  distinct = list(range(3000))
  loop = PREFIX + list(range(50, 90)) * 60
  assert ngram_repeat_rate(distinct) == 0.0
  assert ngram_repeat_rate(loop) > 0.95
  assert tail_compression(loop) < 0.1 < tail_compression(distinct)


def test_first_numeric_match():
  t = 'so 50% of $50,000 is $25,000. Wait, but 25000 again'
  assert first_numeric_match(t, '25000') == t.index('25,000')
  assert first_numeric_match(t, '7') is None


def test_first_stated_match():
  from loop_metrics import first_stated_match
  q = 'She gets an annual pension of $50,000/year. After 20 years she gets 5% per year.'
  t = ('after 20 years, 5% of $50,000 per year. 10 * 5% = 50% of the pension. '
       'So, her annual pension would be 50% of $50,000, which is $25,000.')
  assert first_stated_match(t, '25000', q) == t.index('25,000')
  assert first_stated_match(t, '50000', q) is None          # given in the question
  assert first_stated_match('we have 25 apples and 3 pears', '25', '') is None  # not stated as a result


def test_outcome_labels():
  assert outcome(True, True, 5, True) == 'correct'
  assert outcome(False, True, 5, True) == 'reached_then_lost'
  assert outcome(False, True, None, True) == 'loop_or_limit_never_reached'
  assert outcome(False, False, None, False) == 'wrong_never_reached'
