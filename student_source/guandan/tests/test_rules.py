import copy
import random
import unittest
import numpy as np
from guandan.gamecore.engine import GameCore as Guandan
from guandan.botzone.session import Session as GuandanSession
from guandan.actions import candidates
from guandan.features import encode as guandan_encode
from guandan.gamecore.rules import classify, validate, beats


class RulesTest(unittest.TestCase):
    def test_private_view_and_seed_repeatability(self):
        game = Guandan()
        game.reset(seed=95)
        seat = game.current
        baseline = game.view(seat)
        other = [p for p in range(4) if p != seat]
        hands = game.hands
        hands[other[0]][0], hands[other[1]][0] = hands[other[1]][0], hands[other[0]][0]
        self.assertEqual(game.view(seat), baseline)
        baseline['hand'].clear()
        self.assertTrue(game.view(seat)['hand'])
        game.reset(seed=95)
        again = Guandan()
        again.reset(seed=95)
        self.assertEqual(game.view(game.current), again.view(again.current))

    def test_guandan_patterns_and_wildcards(self):
        self.assertEqual(classify([0, 54, 4, 58, 8, 62], "7")[0], "triple_pairs")
        self.assertEqual(classify([0, 1, 2, 4, 5, 6], "7")[0], "three_straight")
        self.assertEqual(classify([0, 36, 40, 44, 48], "7")[0], "flush")
        self.assertIsNone(classify([44, 48, 0, 4, 8], "7"))
        self.assertFalse(validate([4], [4], [52], "2"))
        self.assertTrue(validate([4, 8], [4, 8], [8, 62], "2"))
        self.assertFalse(validate([4, 8], [4, 4], [8, 62], "2"))
        self.assertTrue(beats(("bomb", 1, 6), ("flush", 9, 5)))
        self.assertFalse(beats(("bomb", 12, 5), ("flush", 0, 5)))
        self.assertTrue(beats(("rocket", 0, 4), ("bomb", 14, 10)))

    def test_guandan_claim_preserves_physical_cards_without_substitutions(self):
        self.assertTrue(validate([5, 6], [5, 6], [5, 6], "2"))
        self.assertFalse(validate([5, 6], [5, 6], [59, 60], "2"))
        self.assertFalse(validate([5, 6], [5, 6], [6, 5], "2"))
        self.assertTrue(validate([4, 8], [4, 8], [8, 62], "2"))
        self.assertFalse(validate([4, 8], [4, 8], [62, 62], "2"))
        self.assertFalse(validate([5], [5], [None], "2"))

    def test_guandan_no_tribute_starts_with_previous_winner(self):
        game = Guandan()
        self.assertEqual(game.reset(first=None)["id"], 0)
        self.assertEqual(game.reset(first=2)["id"], 2)
        with self.assertRaisesRegex(ValueError, "opposing team"):
            game.reset(tribute_count=2, first=0, last=2)

    def test_guandan_candidate_capacity_must_leave_room_for_a_reply(self):
        view = {"hand": [8, 9, 10], "level": "2"}
        with self.assertRaisesRegex(ValueError, "at least 2"):
            candidates(view, capacity=1)

    def test_guandan_flush_uses_suits_from_both_decks(self):
        # Botzone rejected this ordinary straight against three Jacks and a pair.
        straight = [90, 42, 98, 50, 54]
        previous = [8, 40, 43, 64, 97]
        self.assertEqual(classify(straight, "2")[0], "straight")
        self.assertFalse(validate(straight, straight, straight, "2", previous))

        # The reverse error also occurred: a real mixed-deck flush was read as a straight.
        previous_flush = [74, 24, 28, 86, 90]
        higher_straight = [27, 85, 87, 37, 41]
        self.assertEqual(classify(previous_flush, "2")[0], "flush")
        self.assertFalse(
            validate(higher_straight, higher_straight, higher_straight, "2", previous_flush)
        )
        replies, _ = candidates(
            {"hand": higher_straight, "level": "2", "last_claim": previous_flush}
        )
        self.assertEqual(replies, [[[], []]])

        flush = [0, 58, 8, 66, 16]
        hand = flush + [17]
        options, _ = candidates({"hand": hand, "level": "7"})
        types = {classify(claim, "7")[0] for _, claim in options}
        self.assertIn("flush", types)
        self.assertIn("straight", types)
        replies, _ = candidates({"hand": hand, "level": "7", "last_claim": previous})
        self.assertTrue(any(classify(claim, "7")[0] == "flush" for _, claim in replies))
        self.assertTrue(all(validate(hand, a, c, "7", previous) for a, c in replies))

    def test_guandan_pair_responses_include_wildcards_and_bombs(self):
        hand = [4, 8, 62, 12, 25, 26, 80, 81, 52, 53, 106, 107]
        previous = [9, 10]
        options, _ = candidates({"hand": hand, "level": "2", "last_claim": previous})
        self.assertTrue(all(validate(hand, a, c, "2", previous) for a, c in options))
        self.assertTrue(
            any(
                set(action) == {4, 12} and classify(claim, "2")[0] == "pair"
                for action, claim in options
            )
        )
        types = {classify(claim, "2")[0] for _, claim in options}
        self.assertTrue({"pass", "pair", "bomb", "rocket"}.issubset(types))
        hand = [25, 26, 29]
        options, _ = candidates({"hand": hand, "level": "2", "last_claim": [27, 79]})
        self.assertEqual(options, [[[], []]])

    def test_guandan_protocol_and_complete_games(self):
        for seed in range(30):
            game = Guandan()
            game.reset(seed, level="234567890JQKA"[seed % 13], tribute_count=seed % 3)
            expected = {}

            def choose(arrays):
                for key, value in expected.items():
                    np.testing.assert_array_equal(arrays[key], value)
                return int(np.flatnonzero(arrays["action_mask"])[-1])

            bots = [GuandanSession(choose) for _ in range(4)]
            glob = dict(game.preparation, level=game.level)
            for p, bot in enumerate(bots):
                bot.handle(
                    {
                        "stage": "deal",
                        "deliver": game.initial_hands[p],
                        "your_id": p,
                        "global": glob,
                    }
                )
            # Reconstruct completed automatic exchanges from public metadata.
            for bot in bots:
                bot._exchange(glob)
            steps = 0
            while not game.done:
                p = game.current
                expected, _, _ = guandan_encode(game.view(p))
                request = {
                    "stage": "play",
                    "global": glob,
                    "history": game.history[-4:],
                    "done": game.finished,
                    "pass_on": (
                        game.last_player if game.last_player in game.finished else -1
                    ),
                }
                action = bots[p].handle(request)
                game.step(action)
                steps += 1
                self.assertLess(steps, 1000)
                self.assertEqual(
                    sorted(c for xs in game.hands + game.played for c in xs),
                    list(range(108)),
                )
            self.assertEqual(sum(game.rewards), 0)
            self.assertTrue(all(game.rewards[p] != 0 for p in game.finished))


if __name__ == "__main__":
    unittest.main()
