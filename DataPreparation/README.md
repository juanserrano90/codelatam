The data preparation currently is made with 5 notebooks and a config.py file that are in the Google drive of Codelatam:

# Data Preparation Notebook 1
Performs the initial data preparation steps for the Supernova (SN) spectral dataset. It involves loading the raw data, standardizing SN names, classifying SN subtypes, and splitting the data into training/validation and testing sets.

Output Files
The final `df_training_validation` and `df_test` DataFrames are saved as CSV files to Google Drive (`/content/drive/MyDrive/Verificacion/`):
*   `/content/drive/MyDrive/Verificacion/training_validation_data.csv`
*   `/content/drive/MyDrive/Verificacion/testing_data.csv`

# Data Preparation Notebook 2
This notebook performs the second step of data preparation for the Supernova (SN) spectral dataset. It loads the `training_validation_data.csv` and applies a data augmentation and balancing scheme, which includes simulating small redshifts/blueshifts and adding telluric line-like spikes to the spectra.

The final augmented training and validation DataFrame is saved as a CSV file, along with a subset of seeded SNe for testing:
* `df_training_validation_augmented_10pc.csv`
* `seeded_sn_for_testing_10pc.csv` 

Files are saved to the current working directory, which is `/content/drive/MyDrive/Verificacion/`

# Data Preparation Notebook 3
This notebook finds the best split into training and validation optimizing over a large number of initial seeds. Saves the values of the seeds in  `saved_seeds_for_split.npy`

# Data Preparation Notebook 4
Now we split 4 train/val sets - this notebooks uses seeds identified as optimal in Data Preparation 3 in `saved_seeds_for_split.npy` to produce 4 validatoin sets. The indices of each validation set are saved as columns in a pandas dataframe saved as a csv file `training_validation_saved_indices.csv`. Note: the validation sets are not exactly the same length so some columns include -1 entries as padding

# Plots Generation Notebook
This notebook generates and saves the images. For each spectrum, a 1D representation and multiple 2D maps based on difference space (Δλ, Δf) are produced at various resolutions and scales. The results are stored in Google Drive, organized by supernova type.

It reads from files `df_training_validation_augmented_10pc.csv` and `seeded_sn_for_testing_10pc.csv` and `testing_data.csv`

The images are saved to `/content/drive/MyDrive/Verificacion/output_images`.