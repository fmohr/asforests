from py_experimenter.experimenter import PyExperimenter
import pandas as pd
from pathlib import Path


if __name__ == "__main__":
    pe = PyExperimenter(experiment_configuration_file_path=f"config/experiments.yaml")
    
    path = Path("missing_experiments.csv")

    if path.exists():
        df_missing = pd.read_csv("missing_experiments.csv")
        df_missing["ensemble_sequence_seed"] = 0
        pe.fill_table_with_rows([dict(row) for _, row in df_missing.iterrows()])
    else:
        pe.fill_table_from_config()