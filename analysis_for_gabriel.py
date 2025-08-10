import os
import glob

def check_dataset():
    base_dir = "/scratch/users/gcabero1/ML"
    images_dir = f"{base_dir}/ml_dataset/images"
    paths_dir = f"{base_dir}/path_dataset/paths"  
    contours_dir = f"{base_dir}/contours_dataset/contours"
    
    # Get image names without .mha
    image_files = glob.glob(f"{images_dir}/*.mha")
    image_models = {os.path.basename(f).replace('.mha', '') for f in image_files}
    
    # Get folder names
    path_folders = {d for d in os.listdir(paths_dir) if os.path.isdir(f"{paths_dir}/{d}")}
    contour_folders = {d for d in os.listdir(contours_dir) if os.path.isdir(f"{contours_dir}/{d}")}
    
    # Find intersection
    has_paths_and_contours = path_folders.intersection(contour_folders)
    complete_models = image_models.intersection(has_paths_and_contours)
    
    print(f"Images: {len(image_models)}")
    print(f"Path folders: {len(path_folders)}")
    print(f"Contour folders: {len(contour_folders)}")
    print(f"Have paths AND contours: {len(has_paths_and_contours)}")
    print(f"Complete models (all 3): {len(complete_models)}")
    
    if complete_models:
        print(f"\nFirst 5 complete models:")
        for model in list(complete_models)[:5]:
            pth_count = len(glob.glob(f"{paths_dir}/{model}/*.pth"))
            ctgr_count = len(glob.glob(f"{contours_dir}/{model}/*.ctgr"))
            print(f"  {model}: {pth_count} paths, {ctgr_count} contours")
    
    return complete_models

def get_vessel_pairs(model_name, paths_dir, contours_dir):
    pth_files = glob.glob(f"{paths_dir}/{model_name}/*.pth")
    pth_vessels = {os.path.splitext(os.path.basename(f))[0] for f in pth_files}
    
    ctgr_files = glob.glob(f"{contours_dir}/{model_name}/*.ctgr") 
    ctgr_vessels = {os.path.splitext(os.path.basename(f))[0] for f in ctgr_files}
    
    return pth_vessels.intersection(ctgr_vessels)

if __name__ == "__main__":
    complete_models = check_dataset()
    
    if complete_models:
        # Check vessel pairs for first few models
        base_dir = "/scratch/users/gcabero1/ML"
        paths_dir = f"{base_dir}/path_dataset/paths"  
        contours_dir = f"{base_dir}/contours_dataset/contours"
        
        total_vessel_pairs = 0
        for model in list(complete_models)[:3]:
            vessels = get_vessel_pairs(model, paths_dir, contours_dir)
            total_vessel_pairs += len(vessels)
            print(f"{model}: {len(vessels)} vessel pairs")
            
        print(f"\nEstimated total vessel pairs: {total_vessel_pairs * len(complete_models) // 3}")
    else:
        print("No complete models found")