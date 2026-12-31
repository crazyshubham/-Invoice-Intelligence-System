import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from inference import predict_invoive_flag as flag


class InvoiceTests(unittest.TestCase):
    @patch.object(flag, "load_model")
    @patch.object(flag.joblib, "load")
    def test_training_order_and_scale(self, load, model):
        frame = pd.DataFrame([[1, 10, 4, 2, 20], [3, 20, 8, 8, 90]],
                             columns=flag.FEATURES)
        load.return_value = StandardScaler().fit(frame)
        model.return_value.predict.return_value = [0, 1]
        result = flag.predict_invoice_flag(frame.iloc[:, ::-1])
        load.assert_called_once_with(flag.SCALER_PATH)
        np.testing.assert_allclose(model.return_value.predict.call_args.args[0],
                                   [[-1] * 5, [1] * 5])
        pd.testing.assert_frame_equal(result[flag.FEATURES], frame)
        self.assertEqual(result["Predicted_Flag"].tolist(), [0, 1])

    def test_missing_feature(self):
        with self.assertRaisesRegex(ValueError, "Freight"):
            flag.predict_invoice_flag({"invoice_quantity": [1]})
