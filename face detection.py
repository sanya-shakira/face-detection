import cv2

# 1. Pre-trained Face Detection model load karein
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. Laptop ka Webcam start karein
cap = cv2.VideoCapture(0)

while True:
    # Webcam se ek-ek frame read karein
    ret, frame = cap.read()
    
    # Image ko grayscale (black & white) mein badlein (detection fast karne ke liye)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Faces detect karein
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    
    # Har chehre ke charo taraf rectangle (box) banayein
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
    # Result ko screen par dikhayein
    cv2.imshow('Face Detection', frame)
    
    # Agar 'q' key press karein toh loop band ho jaye
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Webcam aur windows ko close karein
cap.release()
cv2.destroyAllWindows()