"""
Create a CSV file from the iNaturalist species_counts JSON files containing
for each species: taxon rank, taxon parent, and number of observations.

The research-grade and captive/cultivated results are merged; a taxon found in
both appears once. `count` is the number of research-grade observations and
`captive_count` the number of captive/cultivated observations (both under the
configured licences); rows are sorted by their sum.
"""
import argparse
import json
import os
import sys

import pandas as pd
import yaml
from tqdm import tqdm


def load_results(data_src):
    with open(str(data_src), 'r') as f:
        data = json.load(f)
    # dataframe stats
    print(f"\n---\n{data_src}")
    print(f"results: {len(data['results'])}")
    return data['results']


def create_species_data_csv(research_src, captive_src, csv_path):
    rows = {}
    for src, count_col in ((research_src, 'count'), (captive_src, 'captive_count')):
        results = load_results(src)
        for r in tqdm(results):
            t = r['taxon']
            row = rows.get(t['id'])
            if row is None:
                row = rows[t['id']] = {
                    'id': t['id'],
                    'name': t['name'],
                    'preferred_common_name': t.get('preferred_common_name'),
                    'taxon': t['rank'],
                    'count': 0,
                    'captive_count': 0,
                    'obs_count': t['observations_count'],
                    'parent_id': t['parent_id'],
                }
            row[count_col] = r['count']

    df = pd.DataFrame(list(rows.values()),
                      columns=['id', 'name', 'preferred_common_name', 'taxon', 'count',
                               'captive_count', 'obs_count', 'parent_id'])
    df = df.assign(_total=df['count'] + df['captive_count']) \
           .sort_values(['_total', 'id'], ascending=[False, True], kind='stable') \
           .drop(columns='_total').reset_index(drop=True)

    # species folders are named after `name`, so names must be unique
    dup = df['name'][df['name'].duplicated(keep=False)]
    if len(dup):
        sys.exit(f"ERROR: duplicate taxon names, nothing written: {sorted(set(dup))}")

    print("\n---\nTaxon counts")
    print(len(df))
    print(df['taxon'].value_counts())
    print(f"research-grade only: {((df['count'] > 0) & (df['captive_count'] == 0)).sum()}, "
          f"captive only: {((df['count'] == 0) & (df['captive_count'] > 0)).sum()}, "
          f"both: {((df['count'] > 0) & (df['captive_count'] > 0)).sum()}")

    print("\n---\nCounts vs observation counts")
    print(df[['count', 'captive_count', 'obs_count']].describe())

    print("\n---\nHow many entries have common names?")
    print(df['preferred_common_name'].notna().sum())

    tmp = csv_path + ".tmp"
    df.to_csv(tmp)
    os.replace(tmp, csv_path)
    print(f"\nWritten: {csv_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    d = os.path.join(cfg["work_dir"], cfg["taxa"]["dir"])
    create_species_data_csv(os.path.join(d, cfg["taxa"]["json_research"]),
                            os.path.join(d, cfg["taxa"]["json_captive"]),
                            os.path.join(d, cfg["taxa"]["csv"]))
