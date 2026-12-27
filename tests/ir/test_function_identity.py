"""Two declarations of ``pointwise`` / ``m.function`` are one function only for the same object.

The registry compared the callables with ``==``: two objects that compare equal shared one
declaration, and the second model evaluated the object of the first. Oracle: the values each object
returns.
"""
import copy
import pickle

import numpy as np

from conatus.ir import CartesianCoordinates, Chebyshev, Domain, Field, pointwise


class Gain:
    """Equal by name, whatever its value."""

    def __init__(self, a):
        self.a = a

    def __call__(self, x):
        return self.a * x

    def method(self, x):
        return self.a * x

    def __eq__(self, other):
        return isinstance(other, Gain)

    def __hash__(self):
        return 1


def _u():
    cs = CartesianCoordinates("x")
    return Field("u", Domain(cs, [Chebyshev(cs["x"], 8, (-1, 1), dealias=1)]))


def test_equal_objects_are_two_functions():
    u, a, b = _u(), Gain(1.0), Gain(4.0)
    ga, gb = pointwise("gain_eq", a)(u), pointwise("gain_eq", b)(u)
    assert ga != gb and ga.numpy_func is a and gb.numpy_func is b
    assert str(ga) == str(gb), "printed under the user's name"


def test_methods_of_equal_objects_are_two_functions():
    u, a, b = _u(), Gain(1.0), Gain(4.0)
    ga, gb = pointwise("gain_meth", a.method)(u), pointwise("gain_meth", b.method)(u)
    assert gb.numpy_func(1.0) == 4.0 and ga.numpy_func(1.0) == 1.0


def test_the_same_object_or_method_is_one_function():
    u, a = _u(), Gain(1.0)
    g, h = pointwise("gain_same", a), pointwise("gain_same", a.method)
    assert g(u) == pointwise("gain_same", a)(u)
    assert h(u) == pointwise("gain_same", a.method)(u) and g(u) != h(u)
    assert pointwise("tanh_same", np.tanh)(u) == pointwise("tanh_same", np.tanh)(u)


def test_copies_keep_their_function():
    u, a = _u(), Gain(3.0)
    g = pointwise("gain_copy", a)
    node = g(u)
    assert copy.deepcopy(node) == node and copy.deepcopy(node).numpy_func is a
    back = pickle.loads(pickle.dumps(node))
    assert back == node and back.numpy_func is a, "pickled by key: the live declaration"
    assert copy.deepcopy(g)(u) == node
