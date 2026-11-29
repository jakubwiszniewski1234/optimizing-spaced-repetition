import glob
import os
import scipy.sparse as sps
import argparse
from datasets import DATA_FOLDER

ALGO_FEATURES = {
    "irt": ["i"],
    "pfa": ["s", "sc", "w", "a"],
    "das3h": ["i", "s", "sc", "w", "a", "tw"],
    "das3h-cj": ["i", "s", "sc", "w", "a", "tw", "cj"],
    "best-lr": ["i", "s", "ic", "sc", "tc", "w", "a"],
}

def combine_sparse_chunks(chunk_folder="./sparse_chunks", final_output_path="X_full.npz"):
    saved_files = sorted(glob.glob(os.path.join(chunk_folder, "*.npz")))
    
    if not saved_files:
        raise FileNotFoundError(f"No .npz files found in {chunk_folder}")
        
    print(f"Found {len(saved_files)} chunks. Combining...")

    chunks = [sps.load_npz(f) for f in saved_files]
    X_full = sps.vstack(chunks, format='csr')

    sps.save_npz(final_output_path, X_full)
    print(f"Successfully saved combined matrix with shape {X_full.shape} to {final_output_path}")
    
    return X_full

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Connect spare chunks of datasets in given fold")
    parser.add_argument("--dataset", type = str, required = True)
    parser.add_argument("--fold", type = int, required = True)
    algo_group = parser.add_mutually_exclusive_group(required=True)
    algo_group.add_argument('--irt', dest='algo', action='store_const', const='irt',
                            help='Train IRT model (X-i).')
    algo_group.add_argument('--pfa', dest='algo', action='store_const', const='pfa',
                            help='Train PFA model (X-sscwa).')
    algo_group.add_argument('--das3h', dest='algo', action='store_const', const='das3h',
                            help='Train DAS3H model (X-isscwatw).')
    algo_group.add_argument('--das3h-cj', dest='algo', action='store_const', const='das3h-cj',
                            help='Train DAS3H-CJ model (X-isscwatwcj).')
    algo_group.add_argument('--best-lr', dest='algo', action='store_const', const='best-lr',
                            help='Train Best-LR model (X-isicsctcwa).')
    
    args = parser.parse_args()
    
    chunks_path = os.path.join(DATA_FOLDER, args.dataset, "folds", f"fold{args.fold}", "sparse_chunks/")
    combine_sparse_chunks(chunks_path, final_output_path=f"X-{''.join(ALGO_FEATURES[args.algo])}")