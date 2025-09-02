import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Could not open webcam.")
    exit()

print("📸 Press SPACE to capture the image or ESC to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    cv2.imshow("Webcam - Press SPACE to capture", frame)

    key = cv2.waitKey(1)
    if key % 256 == 27:  # ESC key
        print("❌ Escape hit, closing...")
        break
    elif key % 256 == 32:  # SPACE key
        img_name = "test/one.jpg"
        cv2.imwrite(img_name, frame)
        print(f"✅ Image saved as {img_name}")
        break

cap.release()
cv2.destroyAllWindows()
