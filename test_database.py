
from database import (
    initialize_db,
    save_detection,
    get_history
)

initialize_db()

save_detection(
    "RF",
    "NORMAL",
    0.095,
    "Mean Power: 1.04"
)

save_detection(
    "Acoustic",
    "SUSPICIOUS",
    -0.108,
    "Dominant Frequency: 14987 Hz"
)

print("\nAETHERHOUND DATABASE TEST")
print("-------------------------")

records = get_history()

for record in records:
    print(record)

print("\nDatabase test completed.")
