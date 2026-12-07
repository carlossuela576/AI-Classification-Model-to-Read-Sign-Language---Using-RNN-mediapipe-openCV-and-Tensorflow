"""Keras -> quantised TFLite, with a Keras-vs-TFLite agreement check."""
from __future__ import annotations

import numpy as np


def convert_to_tflite(model, validate_X=None, select_tf_ops: bool = False,
                      min_agreement: float = 0.9) -> bytes:
    """Convert ``model`` to a dynamic-range quantised TFLite flatbuffer.

    LSTMs should be built with ``unroll=True`` (see models.builders) so that no
    Select-TF-ops are needed; ``select_tf_ops=True`` is an escape hatch for
    other recurrent models, but the result then requires the Flex delegate.

    If ``validate_X`` is given, the converted model's argmax predictions must
    agree with Keras on at least ``min_agreement`` of the samples.
    """
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if select_tf_ops:
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS,
                                               tf.lite.OpsSet.SELECT_TF_OPS]
        converter._experimental_lower_tensor_list_ops = False
    blob = converter.convert()

    if validate_X is not None and len(validate_X):
        agree = tflite_agreement(model, blob, validate_X)
        if agree < min_agreement:
            raise RuntimeError(f"TFLite/Keras agreement {agree:.2f} < {min_agreement}")
    return blob


def tflite_agreement(model, tflite_bytes: bytes, X) -> float:
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    i = interp.get_input_details()[0]["index"]
    o = interp.get_output_details()[0]["index"]
    keras_pred = np.argmax(model.predict(np.asarray(X, dtype=np.float32), verbose=0), axis=1)
    tfl_pred = []
    for row in X:
        interp.set_tensor(i, np.array([row], dtype=np.float32))
        interp.invoke()
        tfl_pred.append(int(np.argmax(interp.get_tensor(o))))
    return float((keras_pred == np.array(tfl_pred)).mean())
