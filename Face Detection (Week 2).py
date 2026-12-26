
import sys
import cv2 as cv

# Load image
path = sys.argv[1] if len(sys.argv) > 1 else "input(2).jpg"

img = cv.imread(path)

if img is None:
    raise FileNotFoundError(f"Could not read image: {path}")

# Load Haar Cascade classifier
cascade_path = cv.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise RuntimeError("Could not load face cascade file")

# Convert image into grayscale
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# Improve image contrast
gray = cv.equalizeHist(gray)

# Detect multiple faces
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.05,
    minNeighbors=5,
    minSize=(30, 30)
)

# Count detected faces
count = len(faces)

# Draw rectangle around each detected face
for i, (x, y, w, h) in enumerate(faces, start=1):

    cv.rectangle(
        img,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    # Label each face
    cv.putText(
        img,
        f"Face {i}",
        (x, y - 10),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

# Display total number of faces
if count == 0:
    label = "No faces detected"
else:
    label = f"Total Faces: {count}"

print(label)

cv.putText(
    img,
    label,
    (10, 30),
    cv.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 0, 255),
    2
)

# Save output image
cv.imwrite("faces_output.jpg", img)

# Display result
cv.imshow("Multiple Face Detection", img)

cv.waitKey(0)
cv.destroyAllWindows()
