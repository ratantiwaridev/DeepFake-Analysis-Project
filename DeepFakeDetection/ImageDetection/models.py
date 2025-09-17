from django.db import models

# Create your models here.

class Image(models.Model):
    """
    Model to store uploaded image files and their detection results.
    """
    image_file = models.ImageField(upload_to='images/')
    is_deepfake = models.BooleanField(null=True, blank=True)
    detection_score = models.FloatField(null=True, blank=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        """
        String representation of the Image object.
        """
        return f"Image {self.id} - Deepfake: {self.is_deepfake}"