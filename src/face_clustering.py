# Identity clustering [20 + 10 marks]: Bulk process all images in the specified folder (Button B), extract
# the detected faces from each image and cluster them to find the number of unique identities. For
# example, your code processed 10 images and there were a total 24 faces detected but these 24 faces
# belong to only 6 distinct people. Your code must:
# a. Read images from one folder
# b. Save the bulk processed images (item c below) to a new folder called “Processed_Images” at
# the same location as the original folder containing the face images.
# c. Bulk processed output images should be the cropped aligned images of size 125 x 125
# (without landmarks). These images are to be saved with the filename format
# “Identity_N_face_M.jpg” (Or any image format such as .png)
# d. Display the clustering results as text on GUI e.g. “Total X images processed in S seconds. Y
# faces detected corresponding to Z unique identities.”
# e. If “Processed_Images” folder does not exist, your code should make a folder by this name. If
# it exists, your code should delete all files inside that folder before saving the new results to
# the folder so that results from two different runs of bulk processing do not mix.