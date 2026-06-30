class Config:
    SEED = 42

    TEXT_MODEL_NAME = "bert-base-uncased"
    IMAGE_MODEL_NAME = "efficientnet_b3"

    TEXT_MODEL_UNFREEZE = "encoder.layer.11|pooler"
    IMAGE_MODEL_UNFREEZE = "blocks.6|conv_head|bn2"
    
    BATCH_SIZE = 4
    TEXT_LR = 2e-5
    IMAGE_LR = 1e-4
    REGRESSOR_LR = 1e-3
    EPOCHS = 30
    DROPOUT = 0.3
    HIDDEN_DIM = 256
    MASS_DIM = 1
    WEIGHT_DECAY = 1e-3

    DISH_CSV_PATH = "data/dish.csv"
    INGREDIENTS_CSV_PATH = "data/ingredients.csv"
    IMAGES_PATH = "data/images"
    SAVE_PATH = "best_model_3.pth"