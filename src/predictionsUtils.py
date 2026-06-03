import os
import joblib
import pandas as pd
import numpy as np
from configUtils import CConfigReader
from datetime import datetime
from loggingUtils import setupLogging, logEvent, getUID
import traceback
import asyncio
import re
from database_utils import setUpDatabase, insertData, fetchMetricsForStatement
from dataUtils import CPreProcessBOI, CPostProcess, CPostProcessParag, CPostProcessGwalia, save_html_report, filter_tally_data, CPostProcessVIS, VISPostCleaningHDFC2732, VISPostCleaningHDFC3648, CPostProcessAbhinav, AbhinavPostCleaning, TestAbhinavPostCleaningWithCsv
from hierarchyHandler import CHierarchyHandler
from embeddingsUtils import COpenAIEmbedding
from tallyExportUtils import CExportTally
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
from dbconfig import AsyncSessionLocal
from decimal import Decimal, ROUND_HALF_UP
import pickle
# sys.path.append(r"\\192.168.1.15\user_data\MITUL\Documents\Nisarg\AccuVelocity")
# from src.Controllers.AVRequestDetailController import CAVRequestDetail

# INT_EMBEDDINGS_DIMENSION = 1536

STR_CUSTOMER_NAME = "Customer Name"
STR_MODELS_KEY_NAME = "models"
STR_ML_MODEL_KEY_NAME = "ml_model"
STR_ENCODER_MODEL_KEY_NAME = "encoder"
STR_MASTER_LEDGER_ENCODER = "ledger_encoder"
STR_TALLY_LEDGER_PRED_ML = "Tally Ledger Predicted (ML)"
STR_CONF_SCORE_ML = "Confidence Score (ML)"
STR_STATEMENT_FORMAT = "statementFormat"
INT_UID = "UID"
STR_SUSPENSE_KEYWORD = "suspense_keywords_middle"
STR_H3_FILTER_LIST = "H3FilterList"

logger = setupLogging(r"logs\main.log", "PredLogger")

# Constants from config file keys in configBankStatement.json
STR_STATEMENT_FORMAT = "statementFormat"
STR_UNIQUE_COLUMN = "uniqueColumn"
STR_EMBEDDING_DIMENSION = "embeddingDimension"
STR_COLUMNS = "columns"
STR_COLUMN_TYPE = "columnType"
STR_DESCRIPTION = "description"
STR_CHEQUENO = "checkNo"
STR_DATE = "date"
STR_BALANCE = "balance"

STR_CRorDR = "crOrDr"
STR_AMOUNT = "amount"
STR_WITHDRAWAL = "withdrawal"
STR_DEPOSIT = "deposit"


class CMachineLearning:
    '''
    Purpose : Encapsulates loading ML/Encoder models from config,
            and generating predictions on new data (which already has embeddings).
    '''

    def __init__(self, 
                 intEmbeddingDim: int,
                strCompanyName: str, 
                strBankKey: str, 
                bDebug: bool = False):
        '''
        Example:
            strCompanyName = "airen_construction"
            strBankKey = "Bank of India"
        '''
        self.intEmbeddingDim = intEmbeddingDim
        self.strCompanyName = strCompanyName
        self.strBankKey = strBankKey
        self.bDebug = bDebug
        self.dictConfigCompany = CConfigReader.MSReadConfigCompany()
        # Path in config: "models" -> [companyName] -> [bankKey]
        self.dictBankModelInfo = self.dictConfigCompany[STR_MODELS_KEY_NAME][self.strCompanyName][self.strBankKey]

        # Load the main classifier model & label encoder
        self.objMlModel = self._MLoadModelObject(self.dictBankModelInfo[STR_ML_MODEL_KEY_NAME])
        self.objEncoderModel = self._MLoadModelObject(self.dictBankModelInfo[STR_ENCODER_MODEL_KEY_NAME])
   
            
    def _MLoadModelObject(self, strModelPath: str):
        '''
        Purpose : Utility to load joblib model from path.
        '''
        if not os.path.exists(strModelPath):
            logEvent(logger, f"Model file not found at {strModelPath}", "error")
            return None
        if self.bDebug:
            logEvent(logger, f"Model file found at {strModelPath}", "info")
        return joblib.load(strModelPath)   
    
    def _MSGetEmbeddingCols(self, df: pd.DataFrame):
        '''
        Purpose : Returns only the embedding columns from the DataFrame.
                Handles numeric vs string column naming.
        '''
        try:
            try:
                df = df[range(self.intEmbeddingDim)]
                if self.bDebug:
                    logEvent(logger, "Embedding columns returned successfully.", "info")
                return df
            except:
                # fallback: string columns "0","1","2"...
                df = df[[str(i) for i in range(self.intEmbeddingDim)]]
                if self.bDebug:
                    logEvent(logger, "Embedding columns returned successfully.", "info")
                return df
        except:
            logEvent(logger, f"An error occurred in fallback method: {traceback.format_exc()}", "error")
        
    def MGetDfWithPrediction(self, dfWithEmbeddings: pd.DataFrame) -> pd.DataFrame:
        '''
        Purpose : 
            1) Extract embeddings from df
            2) Predict using ML
            3) Decode predictions with label encoder
            4) Return a DataFrame with added columns 
            ["Tally Ledger Predicted (ML)", "Confidence Score (ML)"].
        '''
        if self.objMlModel is None or self.objEncoderModel is None:
            logEvent(logger, "Model or Encoder not loaded. Cannot predict.", "error")
            return dfWithEmbeddings

        dfEmbeddingsOnly = self._MSGetEmbeddingCols(dfWithEmbeddings)
        npaPred = self.objMlModel.predict(dfEmbeddingsOnly)
        npaPredProb = self.objMlModel.predict_proba(dfEmbeddingsOnly)
        npaPredConf = npaPredProb.max(axis=1)
        npaPredDecoded = self.objEncoderModel.inverse_transform(npaPred)

        dfWithEmbeddings[STR_TALLY_LEDGER_PRED_ML] = npaPredDecoded
        dfWithEmbeddings[STR_CONF_SCORE_ML] = npaPredConf
        return dfWithEmbeddings
    


def MGetTransactionAmount(row: pd.Series,strCompanyName: str, strBankName: str, logger) -> float:
    """
    Determines the transaction amount and assigns the correct sign based on transaction type.

    **Logic:**
    - If `Payment` (Dr) → **Negative amount (-AMOUNT)**
    - If `Receipt` (Cr) → **Positive amount (+AMOUNT)**
    - If `Contra` (both Dr and Cr exist in a transaction) → **Keep amount as is (AMOUNT)**

    **Parameters:**
    - `row` : Pandas Series representing a single transaction row
    - `logger`: Logger instance for error tracking

    **Returns:**
    - `transaction_amount`: Amount with proper sign adjustment
    """
    dictConfigBankStatement = CConfigReader.MSReadConfigBankStatement()
    dictBankSpec = dictConfigBankStatement[STR_STATEMENT_FORMAT][strBankName]
    
    # Attempt to get the relevant column names; if missing, set to None
    dictColumns = dictBankSpec.get("columns", {})
    colCrDr       = dictColumns.get("crOrDr", None)
    colWithdrawal = dictColumns.get("withdrawal", None)
    colDeposit    = dictColumns.get("deposit", None)
    colAmount     = dictColumns.get("amount", None)

    # Default values
    transaction_amount = 0.0
    transaction_type   = "Receipt"  # Default is Receipt (Cr)

    try:
        # Check if there's a "Cr/Dr" column
        if colCrDr in row and isinstance(row[colCrDr], str):
            if row[colCrDr].upper() == "DR":  # Payment
                transaction_type = "Payment"
                try:
                    transaction_amount = float(str(row.get(colAmount, "0")).replace(",", ""))
                except:
                    transaction_amount = float(row.get(colAmount, 0) or 0)
                transaction_amount = -abs(transaction_amount)  # Ensure negative for Payment

            elif row[colCrDr].upper() == "CR":  # Receipt
                transaction_type = "Receipt"
                try:
                    transaction_amount = float(str(row.get(colAmount, "0")).replace(",", ""))
                except:
                    transaction_amount = float(row.get(colAmount, 0) or 0)
                transaction_amount = abs(transaction_amount)  # Ensure positive for Receipt

        # Check if Withdrawal/Deposit columns exist
        elif (colWithdrawal in row) or (colDeposit in row):
            withdrawal_val = row.get(colWithdrawal, np.nan)
            deposit_val    = row.get(colDeposit, np.nan)

            if pd.notna(withdrawal_val):  # Payment
                transaction_type = "Payment"
                try:
                    transaction_amount = float(str(withdrawal_val).replace(",", ""))
                except:
                    transaction_amount = float(withdrawal_val or 0)
                transaction_amount = -abs(transaction_amount)  # Ensure negative for Payment

            elif pd.notna(deposit_val):  # Receipt
                transaction_type = "Receipt"
                try:
                    transaction_amount = float(str(deposit_val).replace(",", ""))
                except:
                    transaction_amount = float(deposit_val or 0)
                transaction_amount = abs(transaction_amount)  # Ensure positive for Receipt

        # Fallback: Single 'Amount(INR)' column
        else:
            try:
                transaction_amount = float(str(row.get(colAmount, "0")).replace(",", ""))
            except:
                transaction_amount = float(row.get(colAmount, 0) or 0)

        # Handling Contra Transactions (both Dr and Cr exist)
        if transaction_type not in ["Payment", "Receipt"]:
            transaction_type = "Contra"  # If both Dr and Cr exist, it's Contra
            transaction_amount = abs(transaction_amount)  # Keep amount as is

    except Exception as e:
        logEvent(logger, f"Error in MGetTransactionAmount: {e}", "error")
        logEvent(logger, traceback.format_exc(), "debug")

    return transaction_amount

def extract_balance(balance_str: str) -> Decimal:
    """
    Extracts and converts a balance string to a Decimal, 
    removing commas and handling 'Dr' (debit) and 'Cr' (credit).
    """
    # Default to non-debit
    is_debit = False
    if "Dr" in balance_str or "DR" in balance_str or "-" in balance_str:
        is_debit = True
    
    # Remove all characters except digits and dots
    balance_str_cleaned = re.sub(r"[^\d.]", "", balance_str)

    try:
        # Convert to Decimal
        balance_dec = Decimal(balance_str_cleaned)
        # Negate if debit
        if is_debit:
            balance_dec = -balance_dec

        # Ensure exactly two decimals. Use ROUND_HALF_UP (typical for currency).
        # This avoids any trailing float-like behavior.
        return balance_dec.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
    except:
        # On error, just return 0.00 as Decimal
        return Decimal('0.00')
    
def process_ledger_data(strCompanyName, strBankName, strEncoderPath):
    """
    Processes the ledger data, loads the encoder, and returns the dataframe with the transformed 'MasterLedger'.
    
    :param strCompanyName: The company name used for file path creation
    :param strBankName: The bank name used for file path creation
    :param encoder_path: Path to the joblib encoder file for inverse transformation
    :return: DataFrame with 'MasterLedger' column inverse-transformed
    """
    # Define file path for the numpy file
    strNumpyFilePath = f"data/{strCompanyName}/{strBankName}/embeddings/{strCompanyName}_ledger_embeddings.npy"
    
    # Load the numpy file
    try:
        ledger_embeddings = np.load(strNumpyFilePath)
    except FileNotFoundError:
        raise Exception(f"File not found: {strNumpyFilePath}")
    
    # Create DataFrame
    df = pd.DataFrame(ledger_embeddings)

    # Load the label encoder using joblib
    try:
        label_encoder = joblib.load(strEncoderPath)
    except FileNotFoundError:
        raise Exception(f"Encoder file not found: {strEncoderPath}")
    
    # Adjust DataFrame columns as per the requirement
    df.columns = list(df.columns[:-1]) + ['MasterLedger']

    # Apply inverse transformation on 'MasterLedger'
    df['MasterLedger'] = label_encoder.inverse_transform(df['MasterLedger'].astype(int))
    df['MasterLedger'] = df['MasterLedger'].apply(lambda x: str(x) if pd.notna(x) else "")
    
    return df

async def main_test(dfBankStatement: str, 
                    strCompanyName: str, 
                    strBankName: str, 
                    strFileName: str,
                    strFilePath: str,
                    bDevlopMode: bool = False,
                    bDebug: bool = False,
                    strClientREQID: str = ""):
        dfPredictedWithDuplicates = None
        try:
            
            dtStartDate= datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # Ensure database and tables exist
            await setUpDatabase(logger)
            
            # 1) Preprocess data (embedding)
            
            dictConfigBankStatement = CConfigReader.MSReadConfigBankStatement()
            dictConfigCompany = CConfigReader.MSReadConfigCompany()
            # self.dictConfigBankStatements = CConfigReader.MSReadConfigBankStatement()
            dictBankModelInfo = dictConfigCompany[STR_MODELS_KEY_NAME][strCompanyName][strBankName]
            dictBankSpec = dictConfigBankStatement[STR_STATEMENT_FORMAT][strBankName]
            
            strUniqueColumn = dictBankSpec[STR_UNIQUE_COLUMN]
            intEmbeddingDim = dictBankSpec[STR_EMBEDDING_DIMENSION]
            dictColumns = dictBankSpec[STR_COLUMNS]  # maps from standard keys -> actual column names
            strColumnType = dictBankSpec[STR_COLUMN_TYPE]  # "singleColumn" or "doubleColumn"
            strDescription = dictBankSpec[STR_COLUMNS][STR_DESCRIPTION]
            strChequeNo = dictBankSpec[STR_COLUMNS][STR_CHEQUENO]
            strDate = dictBankSpec[STR_COLUMNS][STR_DATE]
            strBalance = dictBankSpec[STR_COLUMNS][STR_BALANCE]
            strCustomerName = dictBankModelInfo[STR_CUSTOMER_NAME]
            strBankAccountName = dictBankModelInfo[strBankName]
            lsTransactionId = []

            if strBankName == "HDFC_3648":
                dfPredicted = dfBankStatement
            else:
                # 2) Predict
                objML = CMachineLearning(
                    intEmbeddingDim=intEmbeddingDim,
                    strCompanyName= strCompanyName,
                    strBankKey=strBankName,
                    bDebug = bDebug
                )
                dfPredicted = objML.MGetDfWithPrediction(dfBankStatement)
            
                dfPredicted["H1 Ledger"] = dfPredicted["Tally Ledger Predicted (ML)"]
                dfPredicted["H1 Confidence"] = dfPredicted["Confidence Score (ML)"]
                
                dfPredicted["H2 Ledger"] = None
                dfPredicted["H2 Confidence"] = None
                dfPredicted["H3 Ledger"] = None
                dfPredicted["H3 Confidence"] = None
                
                dictCompanyConfig = CConfigReader.MSReadConfigCompany()
                #dictBankModel = dictCompanyConfig[STR_MODELS_KEY_NAME]["airen_construction"]["Bank of India"]
                dictBankModel = dictCompanyConfig[STR_MODELS_KEY_NAME][strCompanyName][strBankName]
                mainThreshold       = dictBankModel.get("ml_model_conf_thresold", 0.0)
                hierarchy2Threshold = dictBankModel.get("hierarchy_2_threshold", 0.0)
                hierarchy3Threshold = dictBankModel.get("hierarchy_3_threshold", 0.0)
                
                dfLowConf = dfPredicted[dfPredicted["Confidence Score (ML)"] < mainThreshold]
                
                
                if dfLowConf.empty:
                    if bDebug:
                        logEvent(logger, "No rows below main threshold -> no second-level fallback needed.", "info")
                    pass
                else:

                    embeddingGenerator = COpenAIEmbedding(intEmbeddingDim)

                    objHierarchy = CHierarchyHandler(
                        floatThresholdLevel2=hierarchy2Threshold,
                        floatThresholdLevel3=hierarchy3Threshold,
                        strCompanyName= strCompanyName,
                        strBankName= strBankName,
                        bDebug = bDebug
                    )
                    dfPredicted["H3 Ledger"] = None
                    dfPredicted["H3 Confidence"] = None
                    
                    filter_list = dictBankModelInfo[STR_H3_FILTER_LIST]
                    
                    dfLowConf[strDescription] = dfLowConf[strDescription].str.upper()  # Convert to uppercase
                    dfLowConfCheck = dfLowConf[~dfLowConf[strDescription].str.contains('|'.join(map(re.escape, filter_list)), na=False)]
                    
                    dfLowConfCheck1 = dfLowConfCheck[dfLowConfCheck["H1 Confidence"] >= 0.3]
                    
                    if not dfLowConfCheck.empty:
                        dfLowConf = dfLowConfCheck
        
                    dfLowConf = dfLowConf.reset_index()
                    
                    dfRefinedH3 = await objHierarchy.MHandleHierarchy3(dfStillUncertain= dfLowConf, embeddingGenerator= embeddingGenerator, dictConfig= dictBankModelInfo)
                    # for idx in dfLowConf.index:
                    #     h3Ledger = dfRefinedH3.at[idx, "Most Similar Ledger (H3)"]
                    #     h3Conf   = dfRefinedH3.at[idx, "Similarity Score (H3)"]
                        
                    #     dfPredicted.at[idx, "H3 Ledger"] = h3Ledger
                    #     dfPredicted.at[idx, "H3 Confidence"] = h3Conf
                        
                    #     dfPredicted.at[idx, "Tally Ledger Predicted (ML)"]  = h3Ledger
                    #     dfPredicted.at[idx, "Confidence Score (ML)"]        = dfRefinedH3.at[idx, "Similarity Score (H3)"]
                    
                    for i in range(len(dfLowConf)):
                        original_idx = dfLowConf.at[i, 'index']  # Original index in dfPredicted
                        h3Ledger = dfRefinedH3.at[i, "Most Similar Ledger (H3)"]
                        h3Conf   = dfRefinedH3.at[i, "Similarity Score (H3)"]

                        dfPredicted.at[original_idx, "H3 Ledger"] = h3Ledger
                        dfPredicted.at[original_idx, "H3 Confidence"] = h3Conf
                        dfPredicted.at[original_idx, "Tally Ledger Predicted (ML)"] = h3Ledger
                        dfPredicted.at[original_idx, "Confidence Score (ML)"] = h3Conf
            
            

            if strBankName == "Bank of India":
                # 6) Post-process: Tally Excel & XML
                postProcessor = CPostProcess(
                    dfInput= dfPredicted,
                    strBankName = strBankName,
                    dictBankSpec=dictConfigBankStatement[STR_STATEMENT_FORMAT][strBankName], 
                    strTallyBankName = dictBankModelInfo[strBankName]
                )
            elif strBankName == "ICICI Bank":
                postProcessor = CPostProcessParag(
                    dfInput= dfPredicted,
                    strBankName = strBankName,
                    dictBankSpec=dictConfigBankStatement[STR_STATEMENT_FORMAT][strBankName], 
                    strTallyBankName = dictBankModelInfo[strBankName]
                )
                
            elif strBankName == "ICICI":
                dfPredicted = AbhinavPostCleaning(dfPredicted)
                # dfPredicted = TestAbhinavPostCleaningWithCsv(dfPredicted,r"\\192.168.1.15\user_data\MITUL\Documents\Nisarg Vyas\BankStatementMlTraining\Temp\Abhinav_Filter_Ledger.csv")
                postProcessor = CPostProcessAbhinav(
                    dfInput= dfPredicted,
                    strBankName = strBankName,
                    dictBankSpec=dictConfigBankStatement[STR_STATEMENT_FORMAT][strBankName], 
                    strTallyBankName = dictBankModelInfo[strBankName]
                )
                
            elif strBankName == "BOB":
                suspense_keywords_middle = dictBankModelInfo[STR_SUSPENSE_KEYWORD]
                dfPredicted = filter_tally_data(dfPredicted, suspense_keywords_middle=suspense_keywords_middle)
                postProcessor = CPostProcessGwalia(
                    dfInput= dfPredicted,
                    strBankName = strBankName,
                    dictBankSpec=dictConfigBankStatement[STR_STATEMENT_FORMAT][strBankName], 
                    strTallyBankName = dictBankModelInfo[strBankName]
                )
                
            elif strBankName == "HDFC_2732":
                dfPredicted = VISPostCleaningHDFC2732(dfPredicted)
                postProcessor = CPostProcessVIS(
                    dfInput= dfPredicted,
                    strBankName = strBankName,
                    dictBankSpec=dictConfigBankStatement[STR_STATEMENT_FORMAT][strBankName], 
                    strTallyBankName = dictBankModelInfo[strBankName]
                )
                
            elif strBankName == "HDFC_3648":
                dfPredicted = VISPostCleaningHDFC3648(dfPredicted)
                iTotalTransaction = dfPredicted.shape[0]
                # TO DO: Remove rows where confidence score is 0
                dfPredicted = dfPredicted[dfPredicted["H1 Confidence"] != 0]
                postProcessor = CPostProcessVIS(
                    dfInput= dfPredicted,
                    strBankName = strBankName,
                    dictBankSpec=dictConfigBankStatement[STR_STATEMENT_FORMAT][strBankName], 
                    strTallyBankName = dictBankModelInfo[strBankName]
                )
            
            # Generate Prediction File
            dir_path_excel = f"data/{strCompanyName}/{strBankName}/processed/Predictions/"
            os.makedirs(dir_path_excel, exist_ok=True)
            exportPathExcel = f"{dir_path_excel}TallyPredicted_{strFileName}.xlsx"
            # CExportTally.MSaveToExcel(dfPredicted, exportPathExcel)
            
            # Generate Tally Excel
            dfTallyExcel = postProcessor.MConvertToTallyExcel(dfPredicted)
            dir_path_excel = f"data/{strCompanyName}/{strBankName}/processed/TallyExcel/"
            os.makedirs(dir_path_excel, exist_ok=True)
            exportPathExcel = f"{dir_path_excel}TallyExcel_{strFileName}.xlsx"
            CExportTally.MSaveToExcel(dfTallyExcel, exportPathExcel)
            
            # Generate Tally XML
            xmlTally = postProcessor.MCreateTallyXML(dfPredicted, strCompanyName= strCompanyName, strCustomerName = strCustomerName)
            dir_path_xml = f"data/{strCompanyName}/{strBankName}/processed/TallyXML/"
            os.makedirs(dir_path_xml, exist_ok=True)
            exportPathXml = f"{dir_path_xml}TallyXML_{strFileName}.xml"
            CExportTally.MSaveToXML(xmlTally, exportPathXml)
            
            if xmlTally is not None:
                intXMLstatus = 1
            else:
                intXMLstatus = 0
            
            dtEndDate = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            intUserId = dictBankModelInfo[INT_UID]

            getUID(intUserId)
            logEvent(logger, f"Inserting data into 'statements'...", "info")
            # Read Excel & XML as Blobs
            with open(exportPathExcel, "rb") as file:
                excel_blob = file.read()
                
            with open(exportPathXml, "rb") as file:
                xml_blob = file.read()
                
            with open(strFilePath, "rb") as file:
                file_data = file.read()
            
            dfBankStatementBlob = pickle.dumps(dfBankStatement)
                
            # Insert into Database (Statements Table)
            statement_data = {
                "blobFileObj": file_data,  
                "strFileName": strFileName,
                "intUserId": intUserId,
                "bDevlopMode": bDevlopMode,
                "blobResponseExcel": excel_blob,
                "blobResponseXml": xml_blob,
                "strClientREQID": strClientREQID,
                "blobStatementDataFrame": dfBankStatementBlob
            }
            
            async with AsyncSessionLocal() as session:
                try:
                    # Start a new transaction
                    await session.begin()

                    intStatementId = await insertData(logger, session, "statements", statement_data)

                    if intStatementId is None:
                        logEvent(logger, f"Failed to insert statement '{strFileName}'!", "error")
                        raise RuntimeError(f"Critical error: Failed to insert statement '{strFileName}'! Terminating program.")
                        # sys.exit(1)  # Uncomment this if you prefer to exit instead of raising an exception.

                    else:
                        logEvent(logger, f"Inserted statement '{strFileName}' with ID {intStatementId} into database.", "info")
                    
                    # logEvent(logger, f"Inserting data into 'statements' completed...", "info")

                    # # Insert into Database (Transactions Table)
                    # logEvent(logger, f"Inserting {len(dfPredicted)} transactions linked to statement ID {intStatementId}...", "info")
                    
                    # --- Insert Transactions ---
                    logEvent(logger, f"Inserting data into 'transactions'...", "info")
                        
                    for idx, row in dfPredicted.iterrows():
                        # Convert date column to datetime (ensure it's a proper datetime object)
                        raw_date = row.get(strDate, None)
                        if pd.notna(raw_date):
                            
                            if isinstance(raw_date, pd.Timestamp):
                                txn_date = raw_date.to_pydatetime()
                            
                            else:
                                raw_date = str(raw_date).strip()  # Ensure string and remove spaces
                                raw_date = raw_date.title()  # Convert month abbreviations to title case (e.g., "JAN" -> "Jan")

                                date_formats = [
                                    "%d/%m/%Y %H:%M",  # 30/04/2024 14:30
                                    "%d/%m/%Y",        # 30/04/2024
                                    "%d/%m/%Y",        # 30/04/2024
                                    "%d/%m/%y",        # 04/05/24 (new format for two-digit year)
                                    "%d-%m-%Y",        # 30-04-2024
                                    "%d-%m-%y",        # 04-05-24 (new format for two-digit year)
                                    "%m/%d/%Y %H:%M",  # 4/30/2024 14:30 (US format)
                                    "%m/%d/%Y",        # 4/30/2024 (US format)
                                    "%d-%b-%Y %H:%M",  # 02-Jan-2025 14:30
                                    "%d-%b-%Y",        # 02-Jan-2025
                                    "%d/%b/%Y %H:%M",  # 02/Jan/2025 14:30
                                    "%d/%b/%Y",        # 02/Jan/2025
                                    "%d-%B-%Y %H:%M",  # 02-January-2025 14:30
                                    "%d-%B-%Y",        # 02-January-2025
                                    "%d/%B/%Y %H:%M",  # 02/January/2025 14:30
                                    "%d/%B/%Y",        # 02/January/2025
                                    "%m-%d-%Y %H:%M",  # 4-30-2024 14:30
                                    "%m-%d-%Y",        # 4-30-2024
                                    "%d %b %Y",        # 02 Jan 2025
                                    "%d %B %Y",        # 02 January 2025
                                ]

                                for fmt in date_formats:
                                    try:
                                        txn_date = datetime.strptime(raw_date, fmt)
                                        break  # If parsing succeeds, exit the loop
                                    except ValueError:
                                        continue  # Try the next format if parsing fails
                                
                                else:
                                    txn_date = datetime(2000, 1, 1)  # Default fallback for errors
                        else:
                            txn_date = datetime(2000, 1, 1)  # Default fallback for missing dates
                            
                        transaction_data = {
                            "intStatementId": intStatementId,  # FK from statements table
                            "dateTxnDate": txn_date,  # Proper datetime format
                            "strTxnDescription": str(row.get(strDescription, "")),
                            "intChequeNo": str(row.get(strChequeNo, 0)) if pd.notna(row.get(strChequeNo)) else None,
                            "fltTxnAmount": MGetTransactionAmount(row,strCompanyName, strBankName, logger),
                            "fltBalance": extract_balance(str(row.get(strBalance, 0.0))),
                            "strPredictedTallyLedger": str(row.get("Tally Ledger Predicted (ML)", "")),
                            "fltConfidenceScore": float(row.get("Confidence Score (ML)", 0)) if pd.notna(row.get("Confidence Score (ML)")) else 0.0,
                            "strClientREQID": strClientREQID if strClientREQID else None,
                        }

                        new_txn_id = await insertData(logger, session, "transactions", transaction_data)
                        dfPredicted.at[idx, "intTxnId"] = new_txn_id
                        lsTransactionId.append(new_txn_id)
                    
                    # --- Insert Predictions ---
                    for idx, row in dfPredicted.iterrows():
                        try:
                            predictions_data = {
                                "intTxnID": None if pd.isna(row.get("intTxnId")) else int(row.get("intTxnId")),
                                "strPredTallyLedgerH1": None if pd.isna(row.get("H1 Ledger")) else str(row.get("H1 Ledger")),
                                "fltConfidenceScoreH1": None if pd.isna(row.get("H1 Confidence")) else float(row.get("H1 Confidence")),
                                "strPredTallyLedgerH2": None if pd.isna(row.get("H2 Ledger")) else str(row.get("H2 Ledger")),
                                "fltConfidenceScoreH2": None if pd.isna(row.get("H2 Confidence")) else float(row.get("H2 Confidence")),
                                "strPredTallyLedgerH3": None if pd.isna(row.get("H3 Ledger")) else str(row.get("H3 Ledger")),
                                "fltConfidenceScoreH3": None if pd.isna(row.get("H3 Confidence")) else float(row.get("H3 Confidence")),
                            }
                            
                            # Insert prediction record
                            await insertData(logger, session, "predictions", predictions_data)
                        
                        except Exception as row_error:
                            logEvent(logger, f"Error inserting prediction for transaction ID {row.get('intTxnId', 'Unknown')}: {row_error}", "error")

                    
                    
                    # # --- Fetch Metrics ---
                    # try:
                        
                    #     metrics = await fetchMetricsForStatement(
                    #         logger, 
                    #         intStatementId,
                    #         strFileName, 
                    #         strCustomerName, 
                    #         strBankAccountName, 
                    #         dtStartDate,
                    #         dtEndDate,
                    #         intXMLstatus,
                    #         session
                    #     )
                        
                    #     logEvent(logger, "Fetching metrics completed...", "info")
                        
                    #     try:  
                    #         report_data = {
                    #             "intStatementId": metrics["intStatementId"],
                    #             "strCustomerName": metrics["CustomerName"],
                    #             "strBankAccountName": metrics["Customer Bank Account Name"],
                    #             "fltTimeSaved": metrics["Today Time saved (in minutes)"],
                    #             "strFileName": metrics["Bank Statement File Name"],
                    #             "dtStartDate": metrics["Start Date"],
                    #             "dtEndDate": metrics["End Date"],
                    #             "intTotalTxns": metrics["Total No. of Transactions Found"],
                    #             "intPredictedTxns": metrics["Total No. of Predicted Transactions"],
                    #             "intSuspenseTxns": metrics["Total No. of Suspense Transactions"],
                    #             "intXmlStatus": metrics["XML Status"],
                    #             "strAccuVelocityComments": metrics["AccuVelocity Comments"]
                    #         }

                    #         # Insert into the "report" table
                    #         await insertData(logger, session, "report", report_data)
                    #         logEvent(logger, f"Inserted report data for statement ID {intStatementId}", "info")
                    #     except:
                    #         logEvent(logger, f"Skipping report insertion for statement ID {intStatementId}, XML Status is 0", "error")
                            
                    # except Exception as row_error:
                    #         logEvent(logger, f"Error inserting report for statement ID {intStatementId}: {row_error}", "error")
                            
                            
                    # --- html message ---
                    # if intXMLstatus == 1:
                    #     try:
                    #         save_html_report(metrics, "processed_report.html")
                    #         logEvent(logger, "Email HTML Message Generated Successfully", "info")
                    #     except Exception as row_error:
                    #         logEvent(logger, f"Email HTML Message Generated Successfully: {row_error}", "error")
                    
                    if strCompanyName == "airen_construction":
                        # --- Insert MasterLedgers ---
                        try:
                            logEvent(logger, f"Inserting data into 'masterLedgers'...", "info")
                            df = process_ledger_data(strCompanyName, strBankName, dictBankModelInfo[STR_MASTER_LEDGER_ENCODER])

                            for _, row in df.iterrows():
                                # Prepare master ledger data
                                master_ledger_data = {
                                    "intUserId": intUserId,  
                                    "strLedgerName": row['MasterLedger'],  
                                    "blobLedgerEmbedding": np.array(row.drop('MasterLedger').values, dtype=np.float32).tobytes(),  
                                    "dateCreatedOn": datetime.now(),  
                                    "dateUpdatedOn": datetime.now(),  
                                }
                                # Insert Master Ledger data into database
                                await insertData(logger, session, "masterLedgers", master_ledger_data)
                            logEvent(logger, "Inserting data into 'masterLedgers' completed...", "info")
                            
                        except Exception as row_error:
                                logEvent(logger, f"Error inserting masterLedger", "error")
                            
                    # Commit the transaction
                    await session.commit()

                except Exception as e:
                    logEvent(logger, f"Error during database operations: {str(e)}", "error")
                    await session.rollback()
                
                # --- Remove Duplicate Transactions ---
                logEvent(logger, "Checking for duplicate transactions...", "info")

                dfPredictedWithDuplicates = dfPredicted
                
                try:
                    # Step 1: Find Duplicate Transactions
                    duplicate_txn_query = """
                    WITH DuplicateTransactions AS (
                        SELECT intTxnId
                        FROM (
                            SELECT 
                                intTxnId,
                                dateTxnDate,
                                strTxnDescription,
                                fltTxnAmount,
                                fltBalance,
                                strPredictedTallyLedger,
                                ROW_NUMBER() OVER (
                                    PARTITION BY dateTxnDate, strTxnDescription, fltTxnAmount, fltBalance, strPredictedTallyLedger 
                                    ORDER BY intTxnId
                                ) AS row_num
                            FROM transactions
                        ) t
                        WHERE row_num > 1
                    )
                    SELECT intTxnId FROM DuplicateTransactions;
                    """

                    result = await session.execute(text(duplicate_txn_query))
                    duplicate_txn_ids = [row[0] for row in result.fetchall()]
                    dictAVRes = {}
                    before_count = 0
                    after_count = 0
                    if duplicate_txn_ids:
                        # logEvent(logger, f"Found {len(duplicate_txn_ids)} duplicate transactions....", "info")

                        # # Step 2: Delete from Predictions
                        # delete_predictions_query = text("DELETE FROM predictions WHERE intTxnID IN :txn_ids")
                        # await session.execute(delete_predictions_query, {"txn_ids": tuple(duplicate_txn_ids)})
                        
                        # Step 2: Update Predictions table instead of deleting
                        update_predictions_query = text("UPDATE predictions SET bDuplicate = 1 WHERE intTxnID IN :txn_ids")
                        await session.execute(update_predictions_query, {"txn_ids": tuple(duplicate_txn_ids)})

                        # # Step 3: Delete from Transactions
                        # delete_transactions_query = text("DELETE FROM transactions WHERE intTxnId IN :txn_ids")
                        # await session.execute(delete_transactions_query, {"txn_ids": tuple(duplicate_txn_ids)})
                        
                        # Step 3: Update Transactions table instead of deleting
                        update_duplicates_query = text("UPDATE transactions SET bDuplicate = 1 WHERE intTxnId IN :txn_ids")
                        await session.execute(update_duplicates_query, {"txn_ids": tuple(duplicate_txn_ids)})

                        # Step 4: Remove those IDs from dfPredicted
                        #         We only keep rows whose intTxnId is NOT in the duplicate_txn_ids list
                        before_count = len(dfPredicted)
                        dfPredicted = dfPredicted[~dfPredicted["intTxnId"].isin(duplicate_txn_ids)]
                        after_count = len(dfPredicted)
                        lsTransactionId = dfPredicted["intTxnId"].tolist()
                       
                        logEvent(logger, f"Found {before_count - after_count} duplicate transactions....", "info")
                        logEvent(logger, 
                                f"Found {before_count - after_count} duplicate transactions from database. "
                                f"Filtered dfPredicted from {before_count} to {after_count} rows.", 
                                "info"
                                )

                    else:
                        logEvent(logger, "No duplicate transactions found.", "info")
                    
                    # Estimate Time Save
                    # Assuming each transaction takes 30 seconds accountant time saved
                    strTimeSaved = f"~ 0 min 30 sec" 
                    
                    if lsTransactionId:
                        # Updating EstAccounting time
                        update_transactions_query = text("UPDATE transactions SET EstAccountantTimeSaved = :strTimeSaved WHERE intTxnID IN :txn_ids")
                        await session.execute(update_transactions_query, {"strTimeSaved": strTimeSaved, "txn_ids": tuple(lsTransactionId)})
                    else:
                        print("No transactions to update.")
                    
                    await session.commit()

                except Exception as e:
                    logEvent(logger, f"Error while classifying duplicate transactions: {e}", "error")
                    await session.rollback()
                
                # intDuplicateTxns = 0
                
                if not dfPredicted.empty:
                    
                    logEvent(logger, f"Successfully inserted into Transactions Table for {len(dfPredicted)} transactions.", "info")
                    logEvent(logger, f"Successfully inserted into predictions Table for {len(dfPredicted)} transactions.", "info")
                    
                    # Generate Prediction File
                    dir_path_excel = f"data/{strCompanyName}/{strBankName}/processed/Predictions/"
                    os.makedirs(dir_path_excel, exist_ok=True)
                    exportPathExcel = f"{dir_path_excel}TallyPredicted_{strFileName}.xlsx"
                    CExportTally.MSaveToExcel(dfPredicted, exportPathExcel, intIsCleaned= 1)
                    
                    # Generate Tally Excel
                    dfTallyExcel = postProcessor.MConvertToTallyExcel(dfPredicted)
                    dir_path_excel = f"data/{strCompanyName}/{strBankName}/processed/TallyExcel/"
                    os.makedirs(dir_path_excel, exist_ok=True)
                    exportPathExcel = f"{dir_path_excel}TallyExcel_{strFileName}.xlsx"
                    CExportTally.MSaveToExcel(dfTallyExcel, exportPathExcel, intIsCleaned= 1)
                    
                    # Generate Tally XML
                    xmlTally = postProcessor.MCreateTallyXML(dfPredicted, strCompanyName= strCompanyName, strCustomerName = strCustomerName)
                    dir_path_xml = f"data/{strCompanyName}/{strBankName}/processed/TallyXML/"
                    os.makedirs(dir_path_xml, exist_ok=True)
                    strTallyFileName = f"Bank_Statement_{strCustomerName}_{strClientREQID}_{intStatementId}"
                    exportPathXml = f"{dir_path_xml}TallyXML_{strTallyFileName}.xml"
                    CExportTally.MSaveToXML(xmlTally, exportPathXml, intIsCleaned= 1)
                    
                    intDuplicateTxns = len(dfPredictedWithDuplicates) - len(dfPredicted)
                    
                    try:
                       
                        dictAVRes["strClientREQID"] = strClientREQID
                        dictAVRes["AVXMLGeneratedStatus"] = "Success"
                        dictAVRes["strCustomerName"] = strCustomerName
                        dictAVRes["strAccuVelocityComments"] = "XML Files are Created."
                        dictAVRes["TracebackLogs"] = "-"
                        logEvent(logger, f"Bank Statement Response: {dictAVRes}")
                    except Exception as e:
                        print(f"Error: {e}")
                    
                else:
                    logEvent(logger, "Skipping file exports since all are duplicate values", "warn")
                    try:
                      
                        dictAVRes["strClientREQID"] = strClientREQID
                        dictAVRes["AVXMLGeneratedStatus"] = "Duplicate"
                        dictAVRes["strCustomerName"] = strCustomerName
                        dictAVRes["strAccuVelocityComments"] = "All Transaction are Duplicate"
                        dictAVRes["TracebackLogs"] = "-"
                        intDuplicateTxns = len(dfPredictedWithDuplicates)
                        logEvent(logger, f"Bank Statement Response: {dictAVRes}")
                    except Exception as e:
                        logEvent(logger, traceback.format_exc(), "error")
                    
                # --- Fetch Metrics ---
                try:
                    if strBankName == "HDFC_3648":
                        intTotalTxns = iTotalTransaction
                    else:
                        intTotalTxns = len(dfPredictedWithDuplicates)
                    
                    metrics = await fetchMetricsForStatement(
                        objLogger = logger, 
                        intStatementId = intStatementId,
                        strFileName = strFileName, 
                        strCustomerName = strCustomerName, 
                        strBankAccountName = strBankAccountName, 
                        dtStartDate = dtStartDate,
                        dtEndDate = dtEndDate,
                        intXMLstatus = intXMLstatus,
                        intTotalTxns = intTotalTxns,
                        intDuplicateTxns = intDuplicateTxns,
                        session = session,
                        strCompanyName = strCompanyName,
                        duplicate_txn_ids = duplicate_txn_ids
                    )
                    
                    logEvent(logger, "Fetching metrics completed...", "info")
                    
                    try:  
                        report_data = {
                            "intStatementId": metrics["intStatementId"],
                            "strCustomerName": metrics["CustomerName"],
                            "intUserId": intUserId,
                            "strBankAccountName": metrics["Customer Bank Account Name"],
                            "strTimeSaved": metrics["Current Processing Stats"],
                            "strFileName": metrics["Bank Statement File Name"],
                            "dtStartDate": metrics["Start Execution Time"],
                            "dtEndDate": metrics["End Execution Time"],
                            "intTotalTxns": intTotalTxns,
                            "intPredictedTxns": metrics["Total No. of Predicted Transactions"],
                            "intSuspenseTxns": metrics["Total No. of Suspense Transactions"],
                            "intDuplicateTxns": intDuplicateTxns,
                            "strXmlStatus": metrics["XML Status"],
                            "strAccuVelocityComments": metrics["AccuVelocity Comments"]
                        }
                        
                        # Insert into the "report" table
                        await insertData(logger, session, "report", report_data)
                        logEvent(logger, f"Inserted report data for statement ID {intStatementId}", "info")
                        logEvent(logger, f"List Of Transaction: {lsTransactionId}", "info")
                        
                    except:
                        logEvent(logger, f"Skipping report insertion for statement ID {intStatementId}", "error")
                        logEvent(logger, traceback.format_exc(), "error")
                        
                        
                except Exception as row_error:
                        logEvent(logger, f"Error inserting report for statement ID {intStatementId}: {row_error}", "error")

                
        except Exception as e:
            try:
                dictAVRes={}
                dictAVRes["strClientREQID"] = strClientREQID
                dictAVRes["AVXMLGeneratedStatus"] = "Skipped"
                dictAVRes["strCustomerName"] = strCustomerName
                dictAVRes["strAccuVelocityComments"] = "-"
                dictAVRes["TracebackLogs"] = f"{traceback.format_exc()}"
                intDuplicateTxns = len(dfPredictedWithDuplicates)
            except Exception as e:
                logEvent(logger, traceback.format_exc(), "error")
            logEvent(logger, f"Bank Statement Response: {dictAVRes}")
            logEvent(logger, "Error in main_test:", "error")
            logEvent(logger, traceback.format_exc(), "error")