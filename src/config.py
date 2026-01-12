from dataclasses import dataclass

@dataclass
class TrainConfig:
    model_name: str = "microsoft/deberta-v3-base"
    dataset_name: str = "bigbio/bc5cdr"
    dataset_config: str = "bc5cdr_bigbio_kb"
    text_field: str = "passages"
    entities_field: str = "entities"

    
    max_length: int = 384
   
    stride: int = 128
    
    batch_size: int = 8
    lr: float = 2e-5
    
    
    epochs: int = 3
    weight_decay: float = 0.01

    output_dir: str = "models/documed_ner"
    seed: int = 42




