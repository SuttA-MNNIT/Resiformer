import sys
from src.logger import logging

def error_message_detail(error, error_detail: sys):
    exc_type, exc_value, exc_tb = error_detail.exc_info()

    # This check prevents the crash when no exception is being handled
    if exc_tb is not None:
        file_name = exc_tb.tb_frame.f_code.co_filename
        error_message = f"Error in python script [{file_name}] line [{exc_tb.tb_lineno}]: {str(error)}"
    else:
        # If there's no traceback, just return the plain error message
        error_message = f"Error: {str(error)}"
        
    return error_message

class CustomException(Exception):
    def __init__(self, error_message, error_detail: sys):
        super().__init__(error_message)
        self.error_message = error_message_detail(error_message, error_detail=error_detail)

    def __str__(self):
        return self.error_message