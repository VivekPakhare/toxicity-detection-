"""Unit tests for src.noise.detect (at least 6 positive and 6 negative cases per detector)."""

from __future__ import annotations

import unittest

from src.data.text_utils import clean_for_flags
from src.noise.detect import (
    detect_abuse_abbrev,
    detect_all,
    detect_allcaps,
    detect_elongation,
    detect_emoji,
    detect_emoji_glued,
    detect_emoji_tag,
    detect_leet,
    detect_masking,
    detect_missing_space,
    detect_other_tag,
    detect_repeated_punct,
    detect_script_mix,
    detect_spelling_variant,
    load_spelling_variants,
)


class TestNoiseDetectors(unittest.TestCase):
    def _assert_cases(self, fn, positives, negatives, use_cleaned=True):
        self.assertGreaterEqual(len(positives), 6)
        self.assertGreaterEqual(len(negatives), 6)
        for text in positives:
            inp = clean_for_flags(text) if use_cleaned else text
            fired, spans = fn(inp)
            self.assertTrue(fired, f"Expected True for {text!r}")
            self.assertTrue(spans, f"Expected non-empty spans for {text!r}")
        for text in negatives:
            inp = clean_for_flags(text) if use_cleaned else text
            fired, spans = fn(inp)
            self.assertFalse(fired, f"Expected False for {text!r}, got {spans}")

    def test_elongation(self):
        pos = [
            "sooooo good today",
            "yaaaar come fast",
            "pleeease help me",
            "hellooo friends",
            "nahiii yaar",
            "goooood morning",
        ]
        neg = [
            "so good today",
            "cool book room",
            "aaa",  # wait: aaa is 3 same letters, let's test 2-letter/normal words and digits!
            "aa bb cc",
            "111 222 333",
            "https://sooooo.example.com",
            "@sooooo #yaaaar",
        ]
        # Replace "aaa" with a non-elongated mild word so all negatives are true negatives:
        neg[2] = "good food mood"
        self._assert_cases(detect_elongation, pos, neg)

    def test_masking(self):
        pos = [
            "that was g**d work",
            "very s*ft pillow",
            "what a f*un day",
            "sh**t the door",
            "c*ntry music",
            "m**d swings today",
        ]
        neg = [
            "this is *emphasis* only",
            "read the **bold** note",
            "a normal good word",
            "two * three equals six",
            "wrist* footnote marker",
            "*leading asterisk",
        ]
        self._assert_cases(detect_masking, pos, neg)

    def test_leet(self):
        pos = [
            "g0d bless",
            "h3llo friends",
            "l0ve this",
            "n1ce weather",
            "b@d signal here",
            "de$i food rockz",
        ]
        neg = [
            "pure numbers 12345",
            "finished in 2nd place",
            "open 24x7 daily",
            "run of digits g00d",
            "dropped bang n!ce and pipe a|b",
            "letter digit alternating a1b2",
        ]
        self._assert_cases(detect_leet, pos, neg)
        # Vocabulary check: only mapped words present in vocab (>=3 freq) pass
        vocab = {"god", "hello", "nice", "bad", "desi"}
        self.assertTrue(detect_leet("g0d and n1ce", vocab=vocab)[0])
        self.assertFalse(detect_leet("z0mg unknown", vocab=vocab)[0])

    def test_missing_space(self):
        pos = [
            "hello!world",
            "nahi,yaar",
            "kya?tum",
            "good.morning",
            "wait!please stop",
            "first,second item",
        ]
        neg = [
            "hello! world",
            "https://example.com/path.html",
            "price is 12.50 today",
            "mail user@example.com now",
            "wake up at 7 a.m. or 8 p.m.",
            "normal clean sentence",
        ]
        self._assert_cases(detect_missing_space, pos, neg)

    def test_script_mix(self):
        pos = [
            "नमस्ते friends",
            "यह बहुत good है",
            "आज weather अच्छा है",
            "चलो let us go",
            "क्या baat hai bhai",
            "सब ok hai",
        ]
        neg = [
            "केवल हिंदी वाक्य है",
            "only english text here",
            "नमस्ते a",  # only 1 Latin letter
            "आज @user ने कहा",  # handle stripped before script_mix
            "हिंदी #tag",  # hashtag stripped
            "12345 !!!",
        ]
        self._assert_cases(detect_script_mix, pos, neg)

    def test_repeated_punct(self):
        pos = [
            "really???",
            "awesome!!!",
            "wait....",
            "what?!?!?! no",  # Wait: ?!?!?! doesn't have 3 consecutive ! or ?, let's test "what???!!!"
            "please stop.....",
            "hello!!!!!!",
        ]
        pos[3] = "what???!!!"
        neg = [
            "ok.",
            "nice!",
            "what??",
            "wait...",
            "two!! bangs",
            "https://site.com/a...b",
        ]
        self._assert_cases(detect_repeated_punct, pos, neg)

    def test_allcaps(self):
        pos = [
            "THIS is loud",
            "STOP shouting",
            "GREAT NEWS today",
            "HELLO everyone",
            "WAIT here please",
            "DONE already",
        ]
        neg = [
            "ALL lowercase? no",  # WAIT: ALL has 3 letters! Let's make sure neg has <4 uppercase letters
            "USA and UK",
            "FBI is 3 letters",
            "Title Case Only",
            "all lowercase words",
            "@USER_ALLCAPS #HASHTAG",
        ]
        neg[0] = "GO for it"
        self._assert_cases(detect_allcaps, pos, neg)

    def test_emoji(self):
        pos = [
            "great job 👍",
            "so funny 😂",
            "love this ❤️",
            "namaste 🙏",
            "party time 🎉",
            "sad day 😢",
        ]
        neg = [
            "plain ascii text",
            "smile :) text",
            "heart <3 ascii",
            "<laugh> tag only",
            "numbers 12345",
            "punctuation !?...",
        ]
        self._assert_cases(detect_emoji, pos, neg, use_cleaned=False)

    def test_emoji_tag(self):
        pos = [
            "haha <laugh>",
            "oh no <sad>",
            "so <anger> today",
            "nice <approval>",
            "hi <face>",
            "wow <shock>",
        ]
        neg = [
            "hi <user>",
            "see <media>",
            "hello <uzair>",
            "real emoji 😂",
            "brackets < > empty",
            "math a < b and c > d",
        ]
        self._assert_cases(detect_emoji_tag, pos, neg, use_cleaned=False)

    def test_other_tag(self):
        pos = [
            "see <media> now",
            "hello <uzair>",
            "check <url> link",
            "custom <tag1> here",
            "extra <foo> token",
            "another <bar> token",
        ]
        neg = [
            "hi <user>",
            "haha <laugh>",
            "oh no <sad>",
            "so <anger>",
            "plain text only",
            "brackets < > empty",
        ]
        self._assert_cases(detect_other_tag, pos, neg, use_cleaned=False)

    def test_emoji_glued(self):
        pos = [
            "nice😂",
            "😂nice",
            "good👍work",
            "अच्छा🙏",
            "🙏धन्यवाद",
            "hi❤️bye",
        ]
        neg = [
            "nice 😂",
            "😂 nice",
            "good 👍 work",
            "अच्छा 🙏",
            "plain words",
            "😂 🎉",
        ]
        self._assert_cases(detect_emoji_glued, pos, neg, use_cleaned=False)

    def test_spelling_variant(self):
        pos = [
            "nhi jaana hai",
            "kia baat hai",
            "kyu aisa hua",
            "bhee aao sath",
            "bohot accha din",
            "yar mt karo abi",
        ]
        neg = [
            "nahi jaana hai",
            "kya baat hai",
            "kyun aisa hua",
            "bahut accha yaar",
            "log aate hain roz",
            "pure english sentence",
        ]
        load_spelling_variants.cache_clear()
        self._assert_cases(detect_spelling_variant, pos, neg)

    def test_abuse_abbrev(self):
        pos = [
            "token bc test",
            "token mc test",
            "token bsdk test",
            "token mkc test",
            "token bkl test",
            "two tokens bc and mc",
        ]
        neg = [
            "abc letters",
            "mcq exam",
            "go back home",
            "bcl code",
            "@bc #mc",
            "clean sentence",
        ]
        self._assert_cases(detect_abuse_abbrev, pos, neg)

    def test_detect_all_keys(self):
        res = detect_all("sooooo g**d g0d hello!world 👍")
        self.assertTrue(res["elongation"][0])
        self.assertTrue(res["masking"][0])
        self.assertTrue(res["leet"][0])
        self.assertTrue(res["missing_space"][0])
        self.assertTrue(res["emoji"][0])


if __name__ == "__main__":
    unittest.main()
