## Components of PlateScribe

### 1. Modules

#### `xml_parser.py`

- **Purpose**: Contains functions for parsing XML files and extracting bounding box information.
- **Functions**:
  - `parse_xml_files(path_pattern: str) -> dict`: Parses XML files to extract bounding box coordinates.
  - `save_labels_to_csv(label_dictionary: dict, csv_path: str) -> pd.DataFrame`: Saves extracted bounding box information to a CSV file.
  - `get_image_filename(xml_filename: str) -> str`: Extracts the image filename from an XML file.
  - `extract_image_filenames(df: pd.DataFrame) -> list`: Extracts image filenames from a DataFrame.

#### `bounding_box_verifier.py`

- **Purpose**: Provides functionality to verify bounding boxes on images.
- **Functions**:
  - `verify_bounding_box(image_path: str, xmin: int, ymin: int, xmax: int, ymax: int) -> None`: Displays an image with the specified bounding box overlaid.

#### `model_trainer.py`

- **Purpose**: Responsible for building and training the license plate detection model.
- **Functions**:
  - `build_and_train_model(x_train, y_train, x_test, y_test) -> Model`: Constructs and trains the neural network model using InceptionResNetV2.

#### `data_processor.py`

- **Purpose**: Handles data preprocessing, including image loading and splitting.
- **Functions**:
  - `process_data(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]`: Processes image data and splits it into training and testing sets.

#### `app.py`

- **Purpose**: The main application script using Streamlit for the user interface.
- **Functions**:
  - `detect_objects_in_image(input_image: Image) -> tuple`: Detects objects in the uploaded image and draws bounding boxes.
