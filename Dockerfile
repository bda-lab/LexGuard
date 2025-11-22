# 1. Base Image: Use the specific Python version from your local machine
# using 'slim' variant to keep the image small
FROM python:3.10



# 3. Set the working directory inside the container
WORKDIR /app

# 4. (Optional) Install system dependencies
# If your project relies on tools like GCC, PostgreSQL drivers, or ffmpeg, install them here.
# RUN apt-get update && apt-get install -y \
#     gcc \
#     libpq-dev \
#     && rm -rf /var/lib/apt/lists/*

# 5. Install Python Dependencies
# We copy requirements.txt first to leverage Docker caching. 
# Docker will only re-run this step if requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 6. Copy the rest of the application code
COPY . .