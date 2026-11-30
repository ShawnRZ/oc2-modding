import unittest
from . import CRATES,FOODS,T,SPACE

class Spec(unittest.TestCase):
    def test_food_and_station(self):
        self.assertEqual(CRATES[37422],17)
        self.assertEqual(FOODS[37422,()],9)
        self.assertEqual(FOODS[15926,("chop","DeepFatFryer")],13)
        self.assertEqual(FOODS[28648,("chop","DeepFatFryer")],16)

    def test_time_and_space(self):
        self.assertEqual(T(12),[1,.12,.012])
        self.assertEqual(SPACE["stations"].shape,(48,31))
        self.assertEqual(SPACE["chef_mask"].shape,(4,))
