import glob
import os
import scipy.sparse as sps

def combine_sparse_chunks(chunk_folder="./sparse_chunks", final_output_path="X_full.npz"):
    # 1. Get all .npz chunk files sorted numerically
    saved_files = sorted(glob.glob(os.path.join(chunk_folder, "*.npz")))
    
    if not saved_files:
        raise FileNotFoundError(f"No .npz files found in {chunk_folder}")
        
    print(f"Found {len(saved_files)} chunks. Combining...")

    # 2. Load and stack iteratively to keep memory usage low
    chunks = [sps.load_npz(f) for f in saved_files]
    X_full = sps.vstack(chunks, format='csr')

    # 3. Save combined matrix to disk
    sps.save_npz(final_output_path, X_full)
    print(f"Successfully saved combined matrix with shape {X_full.shape} to {final_output_path}")
    
    return X_full

if __name__ == "__main__":
    combine_sparse_chunks()