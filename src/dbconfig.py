import os
import traceback
from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy import Column, Integer, String, DateTime, Float, Boolean, ForeignKey, BLOB, text, LargeBinary, DECIMAL, ForeignKeyConstraint, Enum, Text
import enum

# Load environment variables
load_dotenv()

# Fetch Database Credentials from .env
DB_CONFIG = {
    "driver": os.getenv("DB_DRIVER"),
    "username": os.getenv("DB_USERNAME"),
    "password": os.getenv("DB_PASSWORD"),
    "host": os.getenv("DB_HOST"),
    "port": int(os.getenv("DB_PORT")),
    "database": os.getenv("DB_NAME"),
}

# Ensure the correct async driver format for aiomysql
if "+pymysql" in DB_CONFIG["driver"]:
    DB_CONFIG["driver"] = DB_CONFIG["driver"].replace("+pymysql", "+aiomysql")

# Corrected Async Database URL
DATABASE_URL = f"{DB_CONFIG['driver']}://{DB_CONFIG['username']}:{DB_CONFIG['password']}@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"

# Create Async Database Engine
async_engine = create_async_engine(
    DATABASE_URL,
    pool_size=10,  # Ensures a pool of connections
    max_overflow=20,  # Allows temporary additional connections if needed
    echo=False,
    pool_recycle=1800,  # Prevents connection timeouts by recycling idle connections
    pool_pre_ping=True  # Checks if connection is alive before using it
)
AsyncSessionLocal = sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False
)

async def get_db_session():
    async with AsyncSessionLocal() as session:
        yield session

# Create Base Class for ORM Models
Base = declarative_base()

# ========================
# Define ORM Models
# ========================


class XMLImportTypeEnum(enum.Enum):
    Manual_Import   = "Manual_Import"
    EXE_Initiated_Request = "EXE_Initiated_Request"
    NOT_APPLICABLE = "NOT_APPLICABLE"

class Statements(Base):
    __tablename__ = "statements"

    intStatementId = Column(Integer, primary_key=True, autoincrement=True)
    blobFileObj = Column(LargeBinary, nullable=True)
    strFileName = Column(String(255), nullable=False)
    intUserId = Column(Integer, nullable=False)  # FK to Users (Not implemented in this task)
    blobResponseExcel = Column(LargeBinary, nullable=True)
    blobResponseXml = Column(LargeBinary, nullable=True)
    bDevlopMode = Column(Boolean, default=False)
    dateCreatedOn = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    dateUpdatedOn = Column(DateTime, server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"))
    strClientREQID = Column(String(255), nullable=True)
    blobStatementDataFrame = Column(LargeBinary, nullable=True)


class Transactions(Base):
    __tablename__ = "transactions"

    intTxnId = Column(Integer, primary_key=True, autoincrement=True)
    intStatementId = Column(Integer, ForeignKey("statements.intStatementId"), nullable=False)
    dateTxnDate = Column(DateTime, nullable=False)
    strTxnDescription = Column(String(255), nullable=False)
    intChequeNo = Column(String(255), nullable=True)
    fltTxnAmount = Column(Float, nullable=False)
    fltBalance = Column(DECIMAL(18,2), nullable=True)
    strPredictedTallyLedger = Column(String(255), nullable=True)
    fltConfidenceScore = Column(Float, nullable=True)
    bDuplicate = Column(Boolean, nullable=False, server_default=text("0"))
    dateCreatedOn = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    dateUpdatedOn = Column(DateTime, server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"))
    strClientREQID = Column(String(255), nullable=True)
    CReqIMPORTEDXMLTimeAt = Column(DateTime(timezone=True), nullable=True, default=None)
    CImportedXML_Type = Column(Enum(XMLImportTypeEnum), nullable=True)
    ClientImportedXMLResponse = Column(String(255), nullable=True, default='999')
    strXMLResponse = Column(Text, nullable=True)
    EstAccountantTimeSaved = Column(String(255), default="NOT_APPLICABLE", nullable=True)   
    # Define the foreign key constraint with ondelete='CASCADE'
    __table_args__ = (
        ForeignKeyConstraint(
            ['intStatementId'],
            ['statements.intStatementId'],
            ondelete='CASCADE'
        ),
    )
    
    
class LogsBankStatement(Base):
    """
    Stores logs related to bank statement processing.
    """
    __tablename__ = "logsBankStatement"

    intLogId = Column(Integer, primary_key=True, autoincrement=True)
    intUserId = Column(Integer, nullable=False)  # FK reference to users
    strLogLevel = Column(String(50), nullable=False)
    strCallerFunction = Column(String(255), nullable=False)
    strLogMessage = Column(String(5000), nullable=False)
    dateCreatedOn = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    
class MasterLedgers(Base):
    __tablename__ = "masterLedgers"

    intMasterLedgerId = Column(Integer, primary_key=True, autoincrement=True)
    intUserId = Column(Integer, nullable=False)  # Assuming 'users' table exists
    strLedgerName = Column(String(255), nullable=False)
    blobLedgerEmbedding = Column(LargeBinary, nullable=False)
    dateCreatedOn = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    dateUpdatedOn = Column(DateTime, server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"))
    
class Predictions(Base):
    __tablename__ = "predictions"

    intPredictionId = Column(Integer, primary_key=True, autoincrement=True)
    intTxnID = Column(Integer, ForeignKey("transactions.intTxnId"), nullable=False)
    strPredTallyLedgerH1 = Column(String(255), nullable=False)
    fltConfidenceScoreH1 = Column(Float, nullable=False)
    strPredTallyLedgerH2 = Column(String(255), nullable=True)
    fltConfidenceScoreH2 = Column(Float, nullable=True)
    strPredTallyLedgerH3 = Column(String(255), nullable=True)
    fltConfidenceScoreH3 = Column(Float, nullable=True)
    bDuplicate = Column(Boolean, nullable=False, server_default=text("0"))
    dateCreatedOn = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    dateUpdatedOn = Column(DateTime, server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"))
    
    __table_args__ = (
        ForeignKeyConstraint(
            ['intTxnID'],
            ['transactions.intTxnId'],
            ondelete='CASCADE'
        ),
    )

class Report(Base):
    __tablename__ = "report"

    intReportId = Column(Integer, primary_key=True, autoincrement=True)
    intStatementId = Column(Integer, ForeignKey("statements.intStatementId"), nullable=False)
    intUserId = Column(Integer, nullable=False) 
    strCustomerName = Column(String(255), nullable=False)
    strBankAccountName = Column(String(255), nullable=False)
    strTimeSaved = Column(String(255), default=0.0)  # Today Time Saved (in minutes)
    strFileName = Column(String(255), nullable=False)  # Bank Statement File Name
    dtStartDate = Column(DateTime, nullable=False)
    dtEndDate = Column(DateTime, nullable=False)
    intTotalTxns = Column(Integer, default=0)  # Total No. of Transactions Found
    intPredictedTxns = Column(Integer, default=0)  # Total No. of Predicted Transactions
    intSuspenseTxns = Column(Integer, default=0)  # Total No. of Suspense Transactions
    intDuplicateTxns = Column(Integer) # Total No. of Duplicated Transactions
    strXmlStatus = Column(String(255), default=0)  # XML Status
    strAccuVelocityComments = Column(String(500), default="-")  # AccuVelocity Comments
    dateCreatedOn = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    dateUpdatedOn = Column(DateTime, server_default=text("CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP"))
    
    # Define the foreign key constraint with ondelete='CASCADE'
    __table_args__ = (
        ForeignKeyConstraint(
            ['intStatementId'],
            ['statements.intStatementId'],
            ondelete='CASCADE'
        ),
    )
    
class ModelRetraining(Base):
    __tablename__ = "modelRetraining"

    intModelID = Column(Integer, primary_key=True, autoincrement=True)
    intUID = Column(Integer, nullable=False)
    strCompanyName = Column(String(255), nullable=False)
    strBankName = Column(String(255), nullable=False)
    intTotalTxns = Column(Integer, nullable=False)
    strModelName = Column(String(255), nullable=False)
    intModelSizeKB = Column(Integer, nullable=False)
    intTrainingTimesec = Column(Integer, nullable=False)
    strEncoderName = Column(String(255), nullable=False)
    floatAccuracy = Column(Float, nullable=False)
    floatPrecision = Column(Float, nullable=False)
    bTest = Column(Boolean, nullable=False, server_default=text("0"))
    dateCreatedOn = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))

# Store ORM Models for Dynamic Access
TABLE_MODELS = {
    "statements": Statements,
    "transactions": Transactions,
    "logsBankStatement": LogsBankStatement,
    "masterLedgers": MasterLedgers,
    "predictions": Predictions,
    "report": Report,
    "modelRetraining": ModelRetraining, 
}

def get_traceback_info():
    """
    Extracts function name, line number, and error message from the latest traceback.
    Returns:
        - function_info (str): "<FunctionName>: Line <LineNumber>"
        - error_message (str): Detailed error message
    """
    exc_type, exc_value, exc_traceback = traceback.sys.exc_info()

    if exc_traceback:
        last_frame = traceback.extract_tb(exc_traceback)[-1]  # Get last traceback frame
        function_name = last_frame.name
        line_number = last_frame.lineno
        error_message = str(exc_value)

        function_info = f"{function_name}: Line {line_number}"
        return function_info, error_message
    return "Unknown", "No traceback available"