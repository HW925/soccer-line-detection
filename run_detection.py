import cv2
import os
import numpy as np
import math

input_folder = "images"
output_folder = "results"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

for filename in os.listdir(input_folder):

    if filename.endswith(".png") or filename.endswith(".jpg"):

        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path)

        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        edges = cv2.Canny(blur, 50, 150)

        height, width = edges.shape
        mask = np.zeros_like(edges)

        mask[int(height * 0.5):, :] = 255

        edges = cv2.bitwise_and(edges, mask)

        cv2.imwrite(os.path.join(output_folder, "edges_" + filename), edges)

        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=80,
            minLineLength=100,
            maxLineGap=20
        )

        line_img = img.copy()

        if lines is not None:

            filtered = []

            for line in lines:
                x1, y1, x2, y2 = line[0]

                angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
                length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

                if (angle < 15 or angle > 75) and length > 100:
                    filtered.append(line)

            for line in filtered:
                x1, y1, x2, y2 = line[0]
                cv2.line(line_img, (x1, y1), (x2, y2), (0, 0, 255), 2)

        cv2.imwrite(os.path.join(output_folder, "lines_" + filename), line_img)

print("Done!")