
import pandas as pd


def preprocess_input(user_input: dict, model_bundle: dict) -> pd.DataFrame:
    """
    Apply the same frequency encoding used during model training.

    Parameters
    ----------
    user_input : dict
        The nine original model features.
    model_bundle : dict
        Saved model and preprocessing information.

    Returns
    -------
    pd.DataFrame
        Processed input in the exact feature order expected by the model.
    """

    input_columns = model_bundle["input_columns"]
    categorical_columns = model_bundle["categorical_columns"]
    frequency_maps = model_bundle["frequency_maps"]
    feature_columns = model_bundle["feature_columns"]

    # Check that all required inputs are provided
    missing_columns = [
        col for col in input_columns if col not in user_input
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required inputs: {missing_columns}"
        )

    # Create a DataFrame using the original training feature order
    input_df = pd.DataFrame(
        [[user_input[col] for col in input_columns]],
        columns=input_columns
    )

    # Apply the saved frequency mappings
    for col in categorical_columns:

        value = str(input_df.at[0, col])

        frequency = frequency_maps[col].get(value, 0)

        input_df[col + "_freq"] = frequency

    # Remove original categorical columns
    input_df.drop(
        columns=categorical_columns,
        inplace=True
    )

    # Match the exact feature order used during training
    input_df = input_df[feature_columns]

    # Ensure all model inputs are numeric
    input_df = input_df.apply(
        pd.to_numeric,
        errors="raise"
    )

    return input_df
