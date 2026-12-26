import unittest

import numpy as np

from pcg_project.model import (
    make_float_model,
    make_linear_svm_model,
    quantize_model,
)


class QuantizedModelTests(unittest.TestCase):
    def test_linear_svm_factory_uses_requested_c_value(self):
        model = make_linear_svm_model(c=0.1)

        self.assertEqual(model.named_steps["linearsvc"].C, 0.1)

    def test_quantized_linear_models_preserve_predictions_on_separable_data(self):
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
        for model_factory in (make_float_model, make_linear_svm_model):
            with self.subTest(model=model_factory.__name__):
                float_model = model_factory()
                float_model.fit(features, labels)
                quantized_model = quantize_model(float_model)

                np.testing.assert_array_equal(
                    quantized_model.predict(features),
                    float_model.predict(features),
                )
                np.testing.assert_array_equal(
                    quantized_model.predict(features),
                    (
                        quantized_model.decision_function(features) >= 0
                    ).astype(np.int64),
                )
                self.assertEqual(quantized_model.weight_int8.dtype, np.int8)


if __name__ == "__main__":
    unittest.main()
