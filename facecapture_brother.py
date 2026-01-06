import cv2
import sys
import os
haar = "face recognition/haarcascade_frontalface_default.xml"#this is the machin learning model for face recognition
dataset = "face recognition/datasets"#these are the pictures of people
subfolder = "stefan"#this folder will store all my pictures
path = os.path.join(dataset,subfolder)
width = 130#width and height of images that the camera will be capturing
height = 100
facecapture = cv2.CascadeClassifier(haar)#this function will apply machine learning model to our data set
webcam = cv2.VideoCapture(0)#camera will only capture the face
count = 1#it will keep a count of how many pictures we are keeping
while count < 30 :
    (_,im) = webcam.read()#this will asign its own name to the image
    grey = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)#converting into greyscale format
    if im is None :
        print("image is not found")
    else:
        grey = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    faces = facecapture.detectMultiScale(grey,1.3,4)#this will asign different values to grey shades
    for (x,y,w,h) in faces :
        cv2.rectangle(im,(x,y),(x+w,y+h),(0,0,255),5)#this will make a rectangle around the face
        face = grey[y:y+h,x:x+w]#measuring the coirdinatres of the width and height of the picture
        faceresize = cv2.resize(face,(width,height))
        cv2.imwrite('% s/% s.png'%(path,count),faceresize)
        count = count + 1
    cv2.imshow("opencv",im)
    key = cv2.waitKey(10)
    if key == 27:
        break
webcam.release()
cv2.destroyAllWindows()