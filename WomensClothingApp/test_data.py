
from utils.data_loader import load_data, get_dataset_summary

df = load_data()

print("Dataset loaded successfully!")
print("Shape:", df.shape)

print("\nDataset Summary:")
for key, value in get_dataset_summary(df).items():
    print(f"{key}: {value}")

print("\nRequired columns:")
for col in ["rating", "recommend_flag", "review_text"]:
    print(f"{col}: {col in df.columns}")
