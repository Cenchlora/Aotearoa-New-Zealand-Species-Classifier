"""
Retrieve every species (and hybrid) with at least one usable iNaturalist
observation in the configured place.

Two species_counts queries are made with the same filters, one for
research-grade observations and one for captive/cultivated observations.
Only observations under the configured licences are counted. Each result is
saved as its own JSON file; 02_create_taxon_csv.py merges them.
A query whose JSON file exists already is skipped; --refresh fetches both again (e.g. before an update
download, so that species recorded since the last run are included).
"""
import argparse
import json
import os
import sys
import time

import requests
import yaml
from retrying import retry
from tqdm import tqdm

# Constants
INAT_URL = "https://api.inaturalist.org/v1/observations/species_counts"
PARAMS = {
    "photos": "true",
    "sounds": "false",
    "taxon_is_active": "true",
    "hrank": "species",
    "include_ancestors": "false",
    "per_page": 500
}
QUERIES = {
    "research": {"quality_grade": "research"},
    "captive": {"captive": "true"},
}


# Retry logic for failed requests (exponential backoff up to 3 attempts)
@retry(stop_max_attempt_number=3, wait_exponential_multiplier=1000, wait_exponential_max=10000)
def fetch_page(params, page_num):
    params = params.copy()
    params["page"] = page_num
    response = requests.get(INAT_URL, params=params)
    if response.status_code != 200:
        raise Exception(f"Failed to fetch page {page_num}: Status {response.status_code}")
    return response.json()


def retrieve_all_species(params, file_path):
    # Initial request to get total_results
    print("Fetching first page to get total results...")
    first_page = fetch_page(params, 1)
    total_results = first_page["total_results"]
    per_page = params["per_page"]
    total_pages = (total_results + per_page - 1) // per_page

    print(f"Total results: {total_results}, Pages to fetch: {total_pages}")

    all_results = first_page["results"]
    failed_pages = []

    # Fetch remaining pages with 1-second delay to respect API rate limits
    for page_num in tqdm(range(2, total_pages + 1), desc="Fetching pages"):
        time.sleep(1)  # 1 request per second to stay below 60/minute
        try:
            data = fetch_page(params, page_num)
            all_results.extend(data["results"])
        except Exception as e:
            print(f"Failed to retrieve page {page_num}: {e}")
            failed_pages.append(page_num)

    if failed_pages:
        # an incomplete species list would silently drop species from the dataset
        sys.exit(f"ERROR: pages {failed_pages} could not be fetched; nothing written. Run again.")
    if len(all_results) != total_results:
        sys.exit(f"ERROR: {len(all_results)} results received, {total_results} expected; "
                 f"nothing written. Run again.")

    output_data = {
        "total_results": total_results,
        "per_page": per_page,
        "pages_retrieved": total_pages,
        "query": params,
        "retrieved_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "results": all_results,
    }

    # Save to file
    tmp = file_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, file_path)
    print(f"\nData saved to {file_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--refresh", action="store_true", help="fetch the lists again even if the JSON files exist")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    target_path = os.path.join(cfg["work_dir"], cfg["taxa"]["dir"])
    os.makedirs(target_path, exist_ok=True)

    base = dict(PARAMS)
    base["place_id"] = cfg["inaturalist"]["place_id"]
    base["license"] = ",".join(cfg["inaturalist"]["licenses"])

    for name, extra in QUERIES.items():
        file_path = os.path.join(target_path, cfg["taxa"][f"json_{name}"])
        if os.path.exists(file_path) and not args.refresh:
            print(f"[skip] {file_path} exists")
            continue
        print(f"== {name} ==")
        retrieve_all_species({**base, **extra}, file_path)
