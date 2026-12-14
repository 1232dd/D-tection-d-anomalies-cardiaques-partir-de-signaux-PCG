import unittest

import numpy as np

from pcg_project.model import make_float_model, quantize_model


class QuantizedModelTests(unittest.TestCase):
    def test_quantized_model_preserves_predictions_on_separable_data(self):
        features = np.array(
            [
                [-3.0, -2.0],
                [-2.0, -3.0],
                [-1.0, -1.5],
                [1.0, 1.5],
                [2.0, 3.0],
                [3.0, 2.0],
            ],
            dtype=np.float32,
        )
        labels = np.array([0, 0, 0, 1, 1, 1])
        float_model = make_float_model()
        float_model.fit(features, labels)
        quantized_model = quantize_model(float_model)

        np.testing.assert_array_equal(
            quantized_model.predict(features), float_model.predict(features)
        )
        self.assertEqual(quantized_model.weight_int8.dtype, np.int8)


if __name__ == "__main__":
    unittest.main()
