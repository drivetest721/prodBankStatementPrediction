import os
import sys
import logging
import logging.handlers
from datetime import datetime
from dbconfig import get_traceback_info

STR_MODELS_KEY_NAME = "models"
STR_ML_MODEL_KEY_NAME = "ml_model"
STR_ENCODER_MODEL_KEY_NAME = "encoder"
STR_TALLY_LEDGER_PRED_ML = "Tally Ledger Predicted (ML)"
STR_CONF_SCORE_ML = "Confidence Score (ML)"
STR_STATEMENT_FORMAT = "statementFormat"
INT_UID = "UID"
UID = 0

LOG_STORAGE = []

def getUID(intUserId):
    global UID 
    UID = intUserId

def setupLogging(strLogFilePath: str = None, 
                logger_name: str = "myLogger") -> logging.Logger:
    """
    Purpose : Sets up a logger instance with file handlers and console handlers, etc.
    
    Inputs  :
        strLogFilePath : The full file path where log messages should be stored.
        logger_name    : A unique name for the logger (useful if you have multiple loggers).

    Output  :
        logger: The configured logger instance.
    
    Example :
        logger = setupLogging("myapp.log", "myCustomLogger")
        logger.info("This is an info message.")
    """

    # If you don’t pass a file path, default to 'app.log'
    if not strLogFilePath:
        strLogFilePath = os.path.join(os.getcwd(), "app.log")

    # Create a logger
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)  # or INFO, etc.

    # If no handlers exist, add them. This avoids adding multiple handlers each time setup is called.
    if not logger.handlers:

        # Create file handler
        file_handler = logging.FileHandler(strLogFilePath, mode='a', encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        
        # Optional: create a rotating file handler, if desired:
        # from logging.handlers import RotatingFileHandler
        # file_handler = RotatingFileHandler(strLogFilePath, maxBytes=5*1024*1024, backupCount=3)
        
        # Create console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)

        # Create a formatter
        formatter = logging.Formatter(
            fmt='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # Attach formatters
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        # Add handlers
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger

def logEvent(logger: logging.Logger, 
            message: str, 
            strLevel: str = 'info'):
    """
    Purpose : Logs an event/message with specified severity level using the provided logger.

    Inputs  :
        logger   : The logger instance from setupLogging().
        message  : The text/string to log.
        strLevel : Log level: 'debug', 'info', 'warn', 'error', etc.
    
    Example :
        logEvent(logger, "File not found", "error")
    """

    # Get caller function name and line number
    function_info, _ = get_traceback_info()
    
    # Store logs in global storage for later bulk insert
    LOG_STORAGE.append({
        "intUserId": UID,  # Static for now
        "strLogLevel": strLevel.upper(),
        "strCallerFunction": function_info,
        "strLogMessage": message,
        "dateCreatedOn": datetime.now()
    })
    
    strLevel = strLevel.lower()
    if strLevel == 'debug':
        logger.debug(message)
    elif strLevel == 'info':
        logger.info(message)
    elif strLevel == 'warn' or strLevel == 'warning':
        logger.warning(message)
    elif strLevel == 'error':
        logger.error(message)
    elif strLevel == 'critical':
        logger.critical(message)
    else:
        logger.info(message)
