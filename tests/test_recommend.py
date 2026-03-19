import unittest

from fastapi import HTTPException

from api.app import recommend


class RecommendEndpointUnitTests(unittest.TestCase):
    def test_unknown_user_returns_404(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            recommend(user_id=999999, top_n=5)
        self.assertEqual(ctx.exception.status_code, 404)

    def test_recommend_returns_top_n_int_item_ids(self) -> None:
        result = recommend(user_id=97, top_n=5)
        self.assertEqual(result["user_id"], 97)
        self.assertEqual(len(result["recommendations"]), 5)
        self.assertTrue(all(isinstance(x, int) for x in result["recommendations"]))


if __name__ == "__main__":
    unittest.main()
