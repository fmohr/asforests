from py_experimenter.experimenter import PyExperimenter
import pathlib
from tqdm import tqdm
import itertools as it
import gzip
import json


if __name__ == "__main__":
    pe = PyExperimenter(experiment_configuration_file_path=f"problem_instance_definitions.yaml")

    # path
    PATH_TO_INSTANCES = "/home/felix/pCloudDrive/research/asforests/problem instances with detailed scores/above n_1"

    # check which are missing
    fields = ["openmlid", "data_seed", "num_possible_ensemble_members", "validation_instances"]
    domains = []
    for field in fields:
        domains.append(pe.config.database_configuration.keyfields[field].values)

    num_configs = 1
    for domain in domains:
        num_configs *= len(domain)
    
    rows = []
    pbar = tqdm(total=num_configs)
    for openmlid, data_seed, num_possible_ensemble_members, validation_instances in it.product(*domains):
        filepath = pathlib.Path(
            f"{PATH_TO_INSTANCES}/{openmlid}/{openmlid}_{data_seed}_{num_possible_ensemble_members}_{validation_instances}.json.gz"
        )

        if not filepath.exists():
        # try:
        #     with gzip.open(filepath, "rt", encoding="utf-8") as f:
        #         json.load(f)  # Check both gzip decompression and JSON validity
        # except FileNotFoundError:
        #     rows.append({
        #         "openmlid": openmlid,
        #         "num_possible_ensemble_members": num_possible_ensemble_members,
        #         "data_seed": data_seed,
        #         "validation_instances": validation_instances,
        #     })
        # except (gzip.BadGzipFile, EOFError, OSError, json.JSONDecodeError) as e:
        #     print(f"Error reading {filepath}: {type(e).__name__}: {e}")
            rows.append({
                "openmlid": openmlid,
                "num_possible_ensemble_members": num_possible_ensemble_members,
                "data_seed": data_seed,
                "validation_instances": validation_instances,
            })
        pbar.update(1)
    pbar.close()
    pe.fill_table_with_rows(rows)