import torch

class Config:

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SEED = 42
    
    OCCURRENCE_THRESHOLD = 0.15
    SPATIAL_COVERAGE_THRESHOLD = 0.20
    
    N_SAMPLES = 100 
    CNN_LAYER = 'layer4'
    VIT_LAYER_INDEX = 6 
    
    PADDING_KERNEL_SIZE = 7
    
    LRP_EPSILON = 1e-2
    

    DATA_DIR = "./data"
    OUTPUT_DIR = "./results"

    BOX_THRESHOLD = 0.3
    TEXT_THRESHOLD = 0.25