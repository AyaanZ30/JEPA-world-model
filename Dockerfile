FROM python:3.12-slim 

# set up working directory inside the container
WORKDIR /app 

# copy dependencies and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy rest of the project files into the computer 
COPY . /app   

CMD ["python", "main.py"]