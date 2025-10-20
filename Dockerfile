FROM public.ecr.aws/lambda/python:3.12

# install build-essential compiler and tools
RUN microdnf update -y && microdnf install -y gcc-c++ make

# Copy requirements.txt and install dependencies
COPY requirements.txt ${LAMBDA_TASK_ROOT}
RUN pip install -r requirements.txt

# Copy the rest of the application code
COPY agent-travel.py ${LAMBDA_TASK_ROOT}

# Set permissions
RUN chmod +x agent-travel.py

#Set the CMD to your handler function
CMD ["agent-travel.lambda_handler"]