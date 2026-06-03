import math
import os
import pandas as pd
import numpy as np
import traceback
import logging
from datetime import datetime
import re
import asyncio
import xml.etree.ElementTree as ET
from typing import Tuple
from configUtils import CConfigReader
from embeddingsUtils import COpenAIEmbedding
from loggingUtils import setupLogging, logEvent
from decimal import Decimal, ROUND_HALF_UP, ROUND_UP, ROUND_CEILING
from typing import Union, Optional
from pathlib import Path

today_date = datetime.now().strftime('%d/%m/%Y')

logger = setupLogging(r".\logs\main.log", "PostProcessLogger") # logger set up

# Constants from config file keys in configBankStatement.json
STR_STATEMENT_FORMAT = "statementFormat"
STR_UNIQUE_COLUMN = "uniqueColumn"
STR_EMBEDDING_DIMENSION = "embeddingDimension"
STR_COLUMNS = "columns"
STR_COLUMN_TYPE = "columnType"
STR_DESCRIPTION = "description"
STR_CHEQUENO = "checkNo"
STR_DATE = "date"
dfNarration_path = os.path.abspath(r"config\narration_config.csv")
dfVoucherno_path = os.path.abspath(r"config\VchNo_config.csv")

dfNarration = pd.read_csv(dfNarration_path)
dfVoucherno = pd.read_csv(dfVoucherno_path)

class CPreProcess:
    '''
    Purpose: Base class for loading and preparing bank statements.
    '''
    def __init__(self, 
                strCompanyName: str,
                strBankName: str, 
                strFilePath: str, 
                strSheetName: str = None, 
                strSkipRows: int = None, 
                strSkipFooter: int = None,
                bDebug: bool = False):
        
        self.strBankName = strBankName
        self.strFilePath = strFilePath
        self.strSheetName = strSheetName
        self.strSkipRows = strSkipRows
        self.strSkipFooter = strSkipFooter

        self.dictConfigBankStatements = CConfigReader.MSReadConfigBankStatement()
        self.dictBankSpec = self.dictConfigBankStatements[STR_STATEMENT_FORMAT][self.strBankName]

        self.strUniqueColumn = self.dictBankSpec[STR_UNIQUE_COLUMN]
        self.intEmbeddingDim = self.dictBankSpec[STR_EMBEDDING_DIMENSION]
        self.dictColumns = self.dictBankSpec[STR_COLUMNS]  # maps from standard keys -> actual column names
        self.strColumnType = self.dictBankSpec[STR_COLUMN_TYPE]  # "singleColumn" or "doubleColumn"
        self.strDescription = self.dictBankSpec[STR_COLUMNS][STR_DESCRIPTION]
        self.strChequeNo = self.dictBankSpec[STR_COLUMNS][STR_CHEQUENO]
        self.strDate = self.dictBankSpec[STR_COLUMNS][STR_DATE]
        # Prepare an embedding object (could be shared if desired):
        self.objEmbedding = COpenAIEmbedding(self.intEmbeddingDim)

        # Placeholders for dataframes
        self.dfBankStatementRaw = pd.DataFrame()
        self.dfBankStatementCleaned = pd.DataFrame()
        self.dfTransactionsWithEmbeddings = pd.DataFrame()
        
        self.bDebug = bDebug
    
    def MLoadFile(self) -> pd.DataFrame:
        '''
        Purpose : Generic method to load XLS/XLSX/CSV, etc. 
                This can be overridden for specialized logic.
        '''
        _, strFileExtension = os.path.splitext(self.strFilePath)
        strFileExtension = strFileExtension.lower()

        if strFileExtension == ".xls":
            # For .xls, we might have multiple tables if using pd.read_html
            # If you know for sure which table index to pick, handle here
            return pd.read_html(self.strFilePath)
        elif strFileExtension in [".xlsx", ".csv"]:
            # For xlsx or csv, read normally
            try:
                if strFileExtension == ".xlsx":
                    dataFrame = pd.read_excel(self.strFilePath, skiprows=self.strSkipRows, skipfooter= self.strSkipFooter)
                else:
                    dataFrame =  pd.read_csv(self.strFilePath, skiprows=self.strSkipRows, skipfooter= self.strSkipFooter, engine="python")
                    
                if self.strUniqueColumn in dataFrame.columns:
                    dataFrame[self.strUniqueColumn] = (
                        dataFrame[self.strUniqueColumn]
                        .astype(str)
                        .str.replace(r'[\r\n]+', ' ', regex=True)
                    )
                    
                return dataFrame
            
            except Exception as e:
                logEvent(logger, f"Error loading file: {self.strFilePath}", "error")
                logEvent(logger, traceback.format_exc(), "error")
                return pd.DataFrame()
        else:
            logEvent(logger, f"Unsupported file extension: {strFileExtension}", "error")
            return pd.DataFrame()

    def MLoadBankStatement(self):
        '''
        Purpose : Loads raw bank statement data into self.dfBankStatementRaw.
                Base approach: just store the first DataFrame or the entire read_html result. 
                Override in child classes if there's bank-specific logic.
        '''
        try:
            rawData = self.MLoadFile()
            if isinstance(rawData, list):
                # if pd.read_html returned multiple tables
                self.dfBankStatementRaw = rawData[0]
            else:
                self.dfBankStatementRaw = rawData
            logger.info()
            if self.bDebug:
                logEvent("Bank statement loaded successfully.", "info")
        except:
            logEvent(logger, f"An error occurred while loading the bank statement: {traceback.format_exc()}", "error")
            
    def MCleanDf(self):
        '''
        Purpose : Basic cleaning of the raw DataFrame.
                For example, dropping rows with no description/uniqueColumn, resetting index, etc.
        '''
        try:
            self.dfBankStatementRaw.columns = self.dfBankStatementRaw.columns.str.strip()
            self.dfBankStatementRaw[self.strUniqueColumn] = self.dfBankStatementRaw[self.strUniqueColumn].replace("nan", np.nan)
            self.dfBankStatementRaw[self.strUniqueColumn] = self.dfBankStatementRaw[self.strUniqueColumn].replace("Nan", np.nan)
            self.dfBankStatementRaw.dropna(subset=[self.strUniqueColumn], inplace=True)
            self.dfBankStatementCleaned = self.dfBankStatementRaw.reset_index(drop=True)
            if self.bDebug:
                logEvent(logger, "Data frame cleaned successfully.", "info")
        except:
            logEvent(logger, f"An error occurred while cleaning the data frame: {traceback.format_exc()}", "error")

    async def MGetDfTransactionsWithEmbeddings(self):
        '''
        Purpose : Fetch embeddings from OpenAI for the unique text column (e.g. Description).
        '''
        try:
            # Convert to string to avoid type issues
            dsStrings = self.dfBankStatementCleaned[self.strUniqueColumn].astype(str)
            dfEmb = await self.objEmbedding.MGetEmbeddingsForSeries(
                dsStrings,
                # model="text-embedding-3-large",  # or read from config if you want
                # dimension=self.intEmbeddingDim
            )
            self.dfTransactionsWithEmbeddings = pd.concat(
                [self.dfBankStatementCleaned, dfEmb],
                axis=1
            )
            if self.bDebug:
                logEvent(logger, "Embeddings fetched successfully.", "info")
        except:
            logEvent(logger, f"An error occurred while fetching embeddings: {traceback.format_exc()}", "error")

    async def MPreProcess(self) -> pd.DataFrame:
        '''
        Purpose : Orchestrates the entire preprocessing pipeline:
                    - Load raw data
                    - Clean 
                    - Get embeddings
        '''
        try:
            self.MLoadBankStatement()
            self.MCleanDf()
            await self.MGetDfTransactionsWithEmbeddings()
            if self.bDebug:
                logEvent(logger, "Preprocessing pipeline completed successfully.", "info")
            return self.dfTransactionsWithEmbeddings
        except:
            logEvent(logger, f"An error occurred during preprocessing: {traceback.format_exc()}", "error")


class CPreProcessBOI(CPreProcess):
    '''
    Purpose : Example specialized class for "Bank of India".
            If .xls returns multiple tables, we pick the correct index, 
            or we do other bank-specific data manipulations.
    '''

    def MLoadBankStatement(self):
        rawData = self.MLoadFile()
        # If read_html returned multiple tables, 
        # assume the second table (index=1) is the actual statement (like old code).
        if isinstance(rawData, list) and len(rawData) > 1:
            self.dfBankStatementRaw = rawData[1]
        else:
            # fallback to first
            self.dfBankStatementRaw = rawData[0] if isinstance(rawData, list) and rawData else pd.DataFrame()
            
class CPreProcessICICI(CPreProcess):
    '''
    Purpose : Example specialized class for "ICICI Bank".
            If .xls returns multiple tables, we pick the correct index, 
            or we do other bank-specific data manipulations.
    '''

    def __init__(self, 
                strCompanyName: str,
                strBankName: str, 
                strFilePath: str, 
                strSheetName: str = None, 
                strSkipRows: int = None, 
                strSkipFooter: int = None,
                bDebug: bool = False):
        super().__init__(strCompanyName, strBankName,strFilePath,strSheetName,strSkipRows,strSkipFooter,bDebug)
        
    
    def MLoadBankStatement(self):
        rawData = self.MLoadFile()
        self.dfBankStatementRaw = rawData

class CPreProcessBOB(CPreProcess):
    '''
    Purpose : Example specialized class for "ICICI Bank".
            If .xls returns multiple tables, we pick the correct index, 
            or we do other bank-specific data manipulations.
    '''

    def __init__(self, 
                strCompanyName: str,
                strBankName: str, 
                strFilePath: str, 
                strSheetName: str = None, 
                strSkipRows: int = None, 
                strSkipFooter: int = None,
                bDebug: bool = False):
        super().__init__(strCompanyName, strBankName,strFilePath,strSheetName,strSkipRows,strSkipFooter,bDebug)
        
    
    def MLoadBankStatement(self):
        rawData = self.MLoadFile()
        self.dfBankStatementRaw = rawData
        
    async def MGetDfTransactionsWithEmbeddings(self):
        '''
        Purpose : Fetch embeddings from OpenAI for the unique text column (e.g. Description).
        '''
        try:
            # Convert to string to avoid type issues
            dsStrings = self.dfBankStatementCleaned[self.strUniqueColumn].astype(str)
            dfEmb = await self.objEmbedding.MGetEmbeddingsForSeries(
                dsStrings,
                model="text-embedding-3-small"
                # dimension=self.intEmbeddingDim
            )
            self.dfTransactionsWithEmbeddings = pd.concat(
                [self.dfBankStatementCleaned, dfEmb],
                axis=1
            )
            if self.bDebug:
                logEvent(logger, "Embeddings fetched successfully.", "info")
        except:
            logEvent(logger, f"An error occurred while fetching embeddings: {traceback.format_exc()}", "error")
        
class CPreProcessHDFC(CPreProcess):
    '''
    Purpose : Example specialized class for "ICICI Bank".
            If .xls returns multiple tables, we pick the correct index, 
            or we do other bank-specific data manipulations.
    '''

    def __init__(self, 
                strCompanyName: str,
                strBankName: str, 
                strFilePath: str, 
                strSheetName: str = None, 
                strSkipRows: int = None, 
                strSkipFooter: int = None,
                bDebug: bool = False):
        super().__init__(strCompanyName, strBankName,strFilePath,strSheetName,strSkipRows,strSkipFooter,bDebug)
    
    def MLoadFile(self) -> pd.DataFrame:
        '''
        Purpose : Generic method to load XLS/XLSX/CSV, etc. 
                This can be overridden for specialized logic.
        '''
        _, strFileExtension = os.path.splitext(self.strFilePath)
        strFileExtension = strFileExtension.lower()

        if strFileExtension == ".xls":
            # For .xls, we might have multiple tables if using pd.read_html
            # If you know for sure which table index to pick, handle here
            dataframe = pd.read_excel(self.strFilePath, skiprows=self.strSkipRows, skipfooter= self.strSkipFooter)
            # Check if the first row's first column contains at least one '*'
            if '*' in str(dataframe.iloc[0, 0]):
                # Remove the first row
                dataframe = dataframe.iloc[1:]
            return dataframe
        elif strFileExtension in [".xlsx", ".csv"]:
            # For xlsx or csv, read normally
            try:
                if strFileExtension == ".xlsx":
                    dataFrame = pd.read_excel(self.strFilePath, sheet_name=self.strSheetName, skiprows=self.strSkipRows)
                else:
                    dataFrame =  pd.read_csv(self.strFilePath, skiprows=self.strSkipRows, skipfooter= self.strSkipFooter, engine="python")
                    
                if self.strUniqueColumn in dataFrame.columns:
                    dataFrame[self.strUniqueColumn] = (
                        dataFrame[self.strUniqueColumn]
                        .astype(str)
                        .str.replace(r'[\r\n]+', ' ', regex=True)
                    )
                    
                return dataFrame
            
            except Exception as e:
                logEvent(logger, f"Error loading file: {self.strFilePath}", "error")
                logEvent(logger, traceback.format_exc(), "error")
                return pd.DataFrame()
        else:
            logEvent(logger, f"Unsupported file extension: {strFileExtension}", "error")
            return pd.DataFrame()
    
    def MLoadBankStatement(self):
        rawData = self.MLoadFile()
        self.dfBankStatementRaw = rawData


class CPostProcess:
    """
    Purpose : 
        Handles final post-processing after you have a DataFrame with predicted ledger columns.
        It uses a dynamic approach to:
        1) Determine 'transaction_amount', 'transaction_type', 'ledger sides' from row data
            via the private method `_MGetTransactionDetails()`.
        2) Create Tally Excel format with MConvertToTallyExcel.
        3) Create Tally XML format with MCreateTallyXML.

        This class reads from a `dictBankSpec` (your bank configuration) to decide how 
        to interpret withdrawal/deposit columns or Cr/Dr columns, ensuring OOP structure.
    """
    
    def __init__(self, dfInput: pd.DataFrame, strBankName: str, dictBankSpec: dict, strTallyBankName: str):
        """
        Inputs :
            dictBankSpec    : The bank-specific dictionary from config, 
                            e.g. statementFormat["ICICI Bank"] 
                            with keys like { 'columns': {...}, 'embeddingDimension': 1536, ... }

            strTallyBankName: The name of the ledger in Tally for the bank
                            e.g. "ICICI A/c" or "Bank Of India (C/a)"
        """
        self.dictConfigBankStatements = CConfigReader.MSReadConfigBankStatement()
        self.dictBankSpec = self.dictConfigBankStatements[STR_STATEMENT_FORMAT][strBankName]

        self.dfInput = dfInput.copy()
        self.strBankName = strBankName
        self.strTallyBankName = strTallyBankName
        self.strTallyBankName = strTallyBankName
        self.strDescription = self.dictBankSpec[STR_COLUMNS][STR_DESCRIPTION]
        self.strChequeNo = self.dictBankSpec[STR_COLUMNS][STR_CHEQUENO]
        self.strDate = self.dictBankSpec[STR_COLUMNS][STR_DATE]

        # Extract columns from config for dynamic usage
        self.columnsDict = self.dictBankSpec.get("columns", {})

    
    def _MGetTransactionDetails(self, row: pd.Series) -> Tuple[float, str, str, str]:
        """
        Purpose : 
            Dynamically figure out:
            - transaction_amount
            - transaction_type  (Payment or Receipt)
            - first_ledger_side (Dr or Cr)
            - second_ledger_side (Cr or Dr)

        Inputs  :
            row : A single transaction row from your DataFrame

        Output  :
            (transaction_amount, transaction_type, first_ledger_side, second_ledger_side)
        """
        colCrDr       = self.columnsDict.get("crOrDr", "Cr/Dr")
        colWithdrawal = self.columnsDict.get("withdrawal", "Withdrawal Amt (INR)")
        colDeposit    = self.columnsDict.get("deposit", "Deposit Amt (INR)")
        colAmount     = self.columnsDict.get("amount",  "Amount(INR)")

        # Defaults
        transaction_amount = 0.0
        transaction_type   = "Receipt"  # default
        first_ledger_side  = "Cr"
        second_ledger_side = "Dr"

        try:
            # If there's a Cr/Dr column
            if colCrDr in row and isinstance(row[colCrDr], str):
                if row[colCrDr].upper() == "DR":
                    try:
                        transaction_amount = float(row.get(colAmount, "0").replace(",", ""))
                    except:
                        transaction_amount = float(row.get(colAmount, 0) or 0)
                    transaction_type   = "Payment"
                    first_ledger_side  = "Dr"
                    second_ledger_side = "Cr"
                else:
                    try:
                        transaction_amount = float(row.get(colAmount, "0").replace(",", ""))
                    except:
                        transaction_amount = float(row.get(colAmount, 0) or 0)
                    transaction_type   = "Receipt"
                    first_ledger_side  = "Cr"
                    second_ledger_side = "Dr"

            # Otherwise, if columns for withdrawal vs deposit
            elif (colWithdrawal in row) or (colDeposit in row):
                withdrawal_val = row.get(colWithdrawal, np.nan)
                deposit_val    = row.get(colDeposit, np.nan)

                if pd.notna(withdrawal_val):
                    try:
                        transaction_amount = float(str(withdrawal_val).replace(",", ""))
                    except:
                        transaction_amount = float(withdrawal_val or 0)
                    transaction_type   = "Payment"
                    first_ledger_side  = "Dr"
                    second_ledger_side = "Cr"
                else:
                    try:
                        transaction_amount = float(str(deposit_val).replace(",", ""))
                    except:
                        transaction_amount = float(deposit_val or 0)
                    transaction_type   = "Receipt"
                    first_ledger_side  = "Cr"
                    second_ledger_side = "Dr"
            else:
                # Fallback if only a single 'Amount(INR)' col with no Cr/Dr
                # Keep defaults: transaction_type=Receipt, first=Cr, second=Dr
                try:
                    transaction_amount = float(row.get(colAmount, "0").replace(",", ""))
                except:
                    transaction_amount = float(row.get(colAmount, 0) or 0)
            
            if self.strBankName == "BOB"or self.strBankName == "HDFC_2732" or self.strBankName == "HDFC_3648":
                if transaction_type == "Payment":
                    transaction_type = "Bank Payment"
                if transaction_type == "Receipt":
                    transaction_type = "Bank Receipt"
                    
            strLedgerPred = row.get("Tally Ledger Predicted (ML)", "Suspense")
            if strLedgerPred == "S New Cash" or strLedgerPred == "HDFC BANK J NEW 3852" or strLedgerPred == "HDFC Currant A/c 2732" or strLedgerPred == "HDFC SB A/c 9199" or strLedgerPred == "HDFC CURRENT (JUNIOR) A/C -7547" or strLedgerPred == "HDFC BANK S NEW 3648" or strLedgerPred == "Kotak Mahindra Bank-0879 S Fee" or strLedgerPred == "HDFC BANK J 2672" or strLedgerPred == "HDFC BANK S 8305" or strLedgerPred == "Kotak Mahindra Bank-0893 J Fee" or strLedgerPred == "Kotak Mahindra Bank-1271 S Payment" or strLedgerPred == "Kotak Mahindra Bank-2827 CC":
                transaction_type = "Contra"

        except Exception as e:
            logEvent(logger, f"Error in _MGetTransactionDetails: {e}", "error")
            logEvent(logger, traceback.format_exc(), "debug")

        return (transaction_amount, transaction_type, first_ledger_side, second_ledger_side)

    
    
    def MCreateNarration(self, row):
        '''
        Purpose : For generating narration from older code. 
                Customize to actual rules or load from CSV patterns, etc.
        '''
        try:
            if not pd.isna(row[self.strChequeNo]):
                last_value = row[self.strDescription].split('/')[-1]
                cheque_no_str = str(row[self.strChequeNo])
                match = re.search(r'\d+', cheque_no_str)
                if match:
                    return f"Cheque No - {str(match.group())}\n{last_value}"

            if row[self.strDescription].startswith('Charges'):
                charge_type = row[self.strDescription].split(':')[1].split('/')[0]
                return f"PAID {charge_type} CHARGES"
            
            for _, config_row in dfNarration.iterrows():
                pattern = config_row['Pattern']
                narration = config_row['Narration']
                if re.search(pattern, row[self.strDescription], re.IGNORECASE):
                    return narration
            
            if '/' in row[self.strDescription]: 
                last_value = row[self.strDescription].split('/')[-1] 
                if last_value == '': 
                    return "None" 
                else: 
                    return last_value
            return row[self.strDescription]
        except Exception as e:
            strTracebackDetails = traceback.format_exc()
            logEvent(logger, f"Error creating narration for row: {strTracebackDetails}", strLevel='error')
            return ""

    
    def MCreateVoucherNo(self, row):
        '''
        Purpose : To create Vch No.
        '''
        try:
            if not pd.isna(row[self.strChequeNo]):
                cheque_no_str = str(row[self.strChequeNo])
                match = re.search(r'\d+', cheque_no_str)
                if match:
                    return f"Cheque No - {str(match.group())}"

            if row[self.strDescription].startswith('Charges'):
                charge_type = row[self.strDescription].split(':')[1].split('/')[0]
                return f"CHARGE"
            
            for _, config_row in dfVoucherno.iterrows():
                pattern = config_row['Pattern']
                narration = config_row['Vch No.']
                if re.search(pattern, row[self.strDescription], re.IGNORECASE):
                    return narration
            
            return "RTGS/NEFT/ONLINE"
        except Exception as e:
            strTracebackDetails = traceback.format_exc()
            logEvent(logger, f"Error creating vchNO2 for row: {strTracebackDetails}", strLevel='error')
            return ""

    def MConvertToTallyExcel(self, 
                            df: pd.DataFrame, 
                            bDebug: bool = False) -> pd.DataFrame:
        """
        Purpose : Dynamically convert the DataFrame to Tally Excel format using 
                the `_MGetTransactionDetails()` method.

        Inputs  :
            df      : DataFrame with your final ledger predictions, etc.
            bDebug  : Debug flag for printing errors

        Output  : 
            A DataFrame that is Tally-friendly, e.g. with columns:
                - Voucher Date
                - Voucher Type Name
                - Voucher Number
                - Ledger Name
                - Ledger Amount
                - Ledger Amount Dr/Cr
                - Voucher Narration
        """
        ledger_entries = []

        try:
            for index, transaction in df.iterrows():
                # 1) get dynamic info
                (amount, transaction_type, first_side, second_side) = self._MGetTransactionDetails(transaction)

                # 2) check if it's "Contra" or normal
                strLedgerPred = transaction.get("Tally Ledger Predicted (ML)", "Suspense")
                voucher_type_name = "Contra" if strLedgerPred.lower() == "cash" else transaction_type

                # 3) Handle SGST+CGST as a special case
                if strLedgerPred == "(as per details) SGST + CGST":
                    half_amount = amount / 2
                    cgst_entry = {  
                        "Voucher Date": transaction.get(self.strDate),
                        "Voucher Type Name": voucher_type_name,
                        "Voucher Number": self.MCreateVoucherNo(transaction),
                        "Ledger Name": "CGST",
                        "Ledger Amount": half_amount,
                        "Ledger Amount Dr/Cr": "Dr",
                        "Voucher Narration": self.MCreateNarration(transaction)
                    }
                    sgst_entry = {
                        "Voucher Date": transaction.get(self.strDate),
                        "Voucher Type Name": voucher_type_name,
                        "Voucher Number": self.MCreateVoucherNo(transaction),
                        "Ledger Name": "SGST",
                        "Ledger Amount": half_amount,
                        "Ledger Amount Dr/Cr": "Dr",
                        "Voucher Narration": self.MCreateNarration(transaction)
                    }
                    bank_entry = {
                        "Voucher Date": transaction.get(self.strDate),
                        "Voucher Type Name": voucher_type_name,
                        "Voucher Number": self.MCreateVoucherNo(transaction),
                        "Ledger Name": self.strTallyBankName,
                        "Ledger Amount": amount,
                        "Ledger Amount Dr/Cr": "Cr",
                        "Voucher Narration": self.MCreateNarration(transaction)
                    }
                    ledger_entries.extend([cgst_entry, sgst_entry, bank_entry])

                else:
                    # normal double-entry lines
                    # line 1: predicted ledger
                    ledger_entries.append({
                        "Voucher Date": transaction.get(self.strDate),
                        "Voucher Type Name": voucher_type_name,
                        "Voucher Number": self.MCreateVoucherNo(transaction),
                        "Ledger Name": strLedgerPred,
                        "Ledger Amount": amount,
                        "Ledger Amount Dr/Cr": first_side,
                        "Voucher Narration": self.MCreateNarration(transaction)
                    })
                    # line 2: bank ledger
                    ledger_entries.append({
                        "Voucher Date": transaction.get(self.strDate),
                        "Voucher Type Name": voucher_type_name,
                        "Voucher Number": self.MCreateVoucherNo(transaction),
                        "Ledger Name": self.strTallyBankName,
                        "Ledger Amount": amount,
                        "Ledger Amount Dr/Cr": second_side,
                        "Voucher Narration": self.MCreateNarration(transaction)
                    })

            # Convert the collected entries to a DataFrame
            ledger_df = pd.DataFrame(ledger_entries)

            # Format the date
            #ledger_df["Voucher Date"] = pd.to_datetime(
            ledger_df["Voucher Date"] = pd.to_datetime(
                ledger_df["Voucher Date"], 
                dayfirst=True, 
                errors='coerce'
            ).dt.strftime('%d-%m-%Y')

            return ledger_df

        except Exception as e:
            strTraceback = traceback.format_exc()
            logEvent(logger, f"Error in MConvertToTallyExcel: {strTraceback}", "error")
            if bDebug:
                print(f"[Debug] MConvertToTallyExcel error: {strTraceback}")
            return pd.DataFrame()

    
    def MCreateTallyXML(self, df: pd.DataFrame, strCompanyName: str, strCustomerName: str, bDebug: bool = False) -> str:
        """
        Purpose : Convert the DataFrame to Tally-compatible XML format using 
                the same dynamic approach for Payment/Receipt logic, 
                plus the SGST+CGST special case.

        Inputs  :
            df            : DataFrame with final ledger predictions
            strCompanyName: The Tally company name to embed in XML

        Output  :
            Path to the generated XML file (e.g. "transactions.xml")
        """
        try:
            envelope = ET.Element("ENVELOPE")
            header = ET.SubElement(envelope, "HEADER")
            ET.SubElement(header, "VERSION").text = "5"
            ET.SubElement(header, "TALLYREQUEST").text = "Import"
            ET.SubElement(header, "TYPE").text = "Data"
            ET.SubElement(header, "ID").text = "Vouchers"

            body = ET.SubElement(envelope, "BODY")
            desc = ET.SubElement(body, "DESC")
            static_vars = ET.SubElement(desc, "STATICVARIABLES")
            ET.SubElement(static_vars, "SVCURRENTCOMPANY").text = strCustomerName

            data = ET.SubElement(body, "DATA")
            tally_msg = ET.SubElement(data, "TALLYMESSAGE")

            intVoucherNo = 1
            for idx, row in df.iterrows():
                # gather dynamic details
                (amount, transaction_type, first_side, second_side) = self._MGetTransactionDetails(row)
                strLedgerPred = row.get("Tally Ledger Predicted (ML)", "Suspense")
                voucher_type_name = "Contra" if strLedgerPred.lower() == "cash" else transaction_type

                # create <VOUCHER>
                voucher = ET.SubElement(tally_msg, "VOUCHER")

                # date self.strDate
                dt_obj = pd.to_datetime(
                    #row.get("Txn Date") or row.get("Transaction Date"), 
                    row.get(self.strDate),
                    dayfirst=True, 
                    errors='coerce'
                )
                dt_str = dt_obj.strftime("%Y%m%d") if not pd.isna(dt_obj) else ""

                # basic voucher fields
                ET.SubElement(voucher, "DATE").text = dt_str
                #ET.SubElement(voucher, "NARRATION").text = row.get("Description") or row.get("Transaction Remarks", "")
                ET.SubElement(voucher, "NARRATION").text = self.MCreateNarration(row)
                ET.SubElement(voucher, "VOUCHERTYPENAME").text = voucher_type_name
                ET.SubElement(voucher, "NUMBERINGSTYLE").text = "Manual"
                ET.SubElement(voucher, "VOUCHERNUMBER").text = self.MCreateVoucherNo(row)
                ET.SubElement(voucher, "PERSISTEDVIEW").text = "Accounting Voucher View"
                

                if strLedgerPred == "(as per details) SGST + CGST":
                    half_amount = amount / 2

                    # SGST
                    ledger_sgst = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_sgst, "LEDGERNAME").text = "SGST"
                    ET.SubElement(ledger_sgst, "ISDEEMEDPOSITIVE").text = "Yes"  # Dr is typically negative
                    ET.SubElement(ledger_sgst, "AMOUNT").text = str(-abs(half_amount))

                    # CGST
                    ledger_cgst = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_cgst, "LEDGERNAME").text = "CGST"
                    ET.SubElement(ledger_cgst, "ISDEEMEDPOSITIVE").text = "Yes"
                    ET.SubElement(ledger_cgst, "AMOUNT").text = str(-abs(half_amount))

                    # Bank
                    ledger_bank = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_bank, "LEDGERNAME").text = self.strTallyBankName
                    ET.SubElement(ledger_bank, "ISDEEMEDPOSITIVE").text = "No"  # Cr typically positive
                    ET.SubElement(ledger_bank, "AMOUNT").text = str(abs(amount))

                else:
                    # line1 (predicted ledger)
                    ledger_entry_1 = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_entry_1, "LEDGERNAME").text = strLedgerPred

                    isDeemedPos_1 = "Yes" if first_side == "Dr" else "No"
                    signed_amount_1 = -amount if first_side == "Dr" else amount
                    ET.SubElement(ledger_entry_1, "ISDEEMEDPOSITIVE").text = isDeemedPos_1
                    ET.SubElement(ledger_entry_1, "AMOUNT").text = str(signed_amount_1)

                    # line2 (bank ledger)
                    ledger_entry_2 = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_entry_2, "LEDGERNAME").text = self.strTallyBankName

                    isDeemedPos_2 = "Yes" if second_side == "Dr" else "No"
                    signed_amount_2 = -amount if second_side == "Dr" else amount
                    ET.SubElement(ledger_entry_2, "ISDEEMEDPOSITIVE").text = isDeemedPos_2
                    ET.SubElement(ledger_entry_2, "AMOUNT").text = str(signed_amount_2)

                intVoucherNo += 1

            # finalize
            # xml_file_name = "transactions.xml"
            # ET.ElementTree(envelope).write(xml_file_name, encoding="utf-8", xml_declaration=True)
            return envelope

        except Exception as e:
            strTrace = traceback.format_exc()
            logEvent(logger, f"Error in MCreateTallyXML: {strTrace}", "error")
            if bDebug:
                print(f"[Debug] MCreateTallyXML error -> {strTrace}")
            return ""


class CPostProcessParag(CPostProcess):
    """
    Custom processing logic for Parag Traders bank statements.
    """
    
    def __init__(self, dfInput, strBankName, dictBankSpec, strTallyBankName):
        super().__init__(dfInput, strBankName, dictBankSpec, strTallyBankName)
        # Initialize a counter for the voucher number
        self._voucher_counter = 0  # Initial voucher number
        self._transaction_counter = 0
        
    def MCreateNarration(self, row):
        """
        Custom narration logic for Parag Traders.
        """
        return row.get(self.strDescription, "")

    def MCreateVoucherNo(self, row):
        """
        Custom Vch No. logic for Parag Traders.
        """
        # Increment transaction counter **only every two transactions**
        if self._transaction_counter % 2 == 0:
            self._voucher_counter += 1  # Increment after every two transactions

        self._transaction_counter += 1  # Increment for each transaction processed

        return str(self._voucher_counter)
    
class CPostProcessGwalia(CPostProcess):
    """
    Custom processing logic for Parag Traders bank statements.
    """
    
    def __init__(self, dfInput, strBankName, dictBankSpec, strTallyBankName):
        super().__init__(dfInput, strBankName, dictBankSpec, strTallyBankName)

    def MCreateNarration(self, row):
        """
        Custom narration logic for Gwalia Sweets.
        """
        description = row.get(self.strDescription, "")
        if isinstance(description, tuple):
            description = " ".join(map(str, description))  # Convert tuple to string
        description = description.replace('(', '')
        description = description.replace(')', '')
        current_datetime = datetime.now().strftime("%d %B %Y %I:%M %p")  # e.g., "30 March 2025 01:31 PM"
        return f"AV-{description} : {current_datetime}"
        
    def MCreateTallyXML(self, df: pd.DataFrame, strCompanyName: str, strCustomerName: str, bDebug: bool = False) -> str:
        """
        Purpose : Convert the DataFrame to Tally-compatible XML format using 
                the same dynamic approach for Payment/Receipt logic, 
                plus the SGST+CGST special case.

        Inputs  :
            df            : DataFrame with final ledger predictions
            strCompanyName: The Tally company name to embed in XML

        Output  :
            Path to the generated XML file (e.g. "transactions.xml")
        """
        try:
            
            strCostCenter = ""
            
            envelope = ET.Element("ENVELOPE")
            header = ET.SubElement(envelope, "HEADER")
            ET.SubElement(header, "VERSION").text = "5"
            ET.SubElement(header, "TALLYREQUEST").text = "Import"
            ET.SubElement(header, "TYPE").text = "Data"
            ET.SubElement(header, "ID").text = "Vouchers"

            body = ET.SubElement(envelope, "BODY")
            desc = ET.SubElement(body, "DESC")
            static_vars = ET.SubElement(desc, "STATICVARIABLES")
            ET.SubElement(static_vars, "SVCURRENTCOMPANY").text = strCustomerName

            data = ET.SubElement(body, "DATA")
            tally_msg = ET.SubElement(data, "TALLYMESSAGE")

            intVoucherNo = 1
            for idx, row in df.iterrows():
                # gather dynamic details
                (amount, transaction_type, first_side, second_side) = self._MGetTransactionDetails(row)
                strLedgerPred = row.get("Tally Ledger Predicted (ML)", "Suspense")
                voucher_type_name = "Contra" if strLedgerPred.lower() == "cash" else transaction_type

                # create <VOUCHER>
                voucher = ET.SubElement(tally_msg, "VOUCHER")

                # date self.strDate
                dt_obj = pd.to_datetime(
                    #row.get("Txn Date") or row.get("Transaction Date"), 
                    row.get(self.strDate),
                    dayfirst=True, 
                    errors='coerce'
                )
                dt_str = dt_obj.strftime("%Y%m%d") if not pd.isna(dt_obj) else ""

                # basic voucher fields
                ET.SubElement(voucher, "DATE").text = dt_str
                #ET.SubElement(voucher, "NARRATION").text = row.get("Description") or row.get("Transaction Remarks", "")
                ET.SubElement(voucher, "NARRATION").text = self.MCreateNarration(row)
                ET.SubElement(voucher, "VOUCHERTYPENAME").text = voucher_type_name
                ET.SubElement(voucher, "NUMBERINGSTYLE").text = "Automatic"
                ET.SubElement(voucher, "PERSISTEDVIEW").text = "Accounting Voucher View"

                if strLedgerPred.startswith("(as per details)") and strLedgerPred.endswith("Card Machine Exp."):
                    
                    # Extract the card name (value after "(as per details)" and before "|")
                    card_name = strLedgerPred.split("(as per details)")[1].split("|")[0].strip()

                    # Convert to Decimal for precision and rounding
                    amount = Decimal(amount).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    machine_exp_amount = (amount * Decimal("0.0082607")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    
                    # Ensure total credit matches total debit exactly
                    card_amount = (amount - machine_exp_amount).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

                    # Compute total debits and credits
                    total_debit = (machine_exp_amount + amount).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    total_credit = card_amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

                    # If there's a mismatch, adjust card_amount to fix it
                    diff = (total_debit - total_credit).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    if diff != Decimal("0.00"):
                        card_amount += diff  # Adjust to fix mismatch
                        
                    if card_amount % 1 != 0:
                        # Round card_amount up to the next whole number
                        card_amount_rounded_up = card_amount.to_integral_value(rounding=ROUND_CEILING)
                        
                        # How much we are adding by rounding up
                        extra = (card_amount_rounded_up - card_amount).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                        
                        # Update card_amount to the rounded-up value
                        card_amount = card_amount_rounded_up
                        
                        # Subtract the extra amount from machine_exp_amount to keep totals balanced
                        machine_exp_amount -= extra
                        # Re-quantize to 2 decimals to avoid leftover fractions
                        machine_exp_amount = machine_exp_amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                        
                    machine_exp_amount = (card_amount - amount).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

                    # Ledger entry for the Card Name
                    ledger_card = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_card, "LEDGERNAME").text = card_name
                    ET.SubElement(ledger_card, "ISDEEMEDPOSITIVE").text = "No"  # Credit
                    ET.SubElement(ledger_card, "AMOUNT").text = str(card_amount)

                    # Ledger entry for Card Machine Exp.
                    ledger_exp = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_exp, "LEDGERNAME").text = "Card Machine Exp."
                    ET.SubElement(ledger_exp, "ISDEEMEDPOSITIVE").text = "Yes"  # Debit
                    ET.SubElement(ledger_exp, "AMOUNT").text = str(-machine_exp_amount)

                    # Bank ledger entry
                    ledger_bank = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_bank, "LEDGERNAME").text = self.strTallyBankName
                    ET.SubElement(ledger_bank, "ISDEEMEDPOSITIVE").text = "Yes"  # Debit
                    ET.SubElement(ledger_bank, "AMOUNT").text = str(-amount)

                elif strLedgerPred.startswith("(as per details)") and strLedgerPred.endswith("+ 4.72 Bank Charges"):
                    
                    amount_adjusted = round(float(amount) - 4.72, 2)

                    ledger_sgst = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_sgst, "LEDGERNAME").text = "Adani Total Gas Ltd"
                    ET.SubElement(ledger_sgst, "ISDEEMEDPOSITIVE").text = "Yes"  # Dr is typically negative
                    ET.SubElement(ledger_sgst, "AMOUNT").text = str(-abs(float(amount - 4.72)))

                    ledger_cgst = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_cgst, "LEDGERNAME").text = "Bank Charges"
                    ET.SubElement(ledger_cgst, "ISDEEMEDPOSITIVE").text = "Yes" # Dr is typically negative
                    ET.SubElement(ledger_cgst, "AMOUNT").text = str(-4.72)

                    ledger_bank = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_bank, "LEDGERNAME").text = self.strTallyBankName
                    ET.SubElement(ledger_bank, "ISDEEMEDPOSITIVE").text = "No"  # Cr typically positive
                    ET.SubElement(ledger_bank, "AMOUNT").text = str(abs(amount))
                    
                elif "RESILIENT INNOVATIONS" in str(row['NARRATION']).strip().upper() or  \
                    "RESILIENTINNOVA" in str(row['NARRATION']).strip().upper() or \
                    "BHARATPEPPG" in str(row['NARRATION']).strip().upper() or \
                    "BHARAT PE" in str(row['NARRATION']).strip().upper():
                        
                    match = re.search(r"NEFT-([A-Z0-9]+)-", str(row['NARRATION']).strip().upper())
                    if match:
                        utr = match.group(1)  # Extract the UTR part
                        # print(f"UTR: {utr}")
                    else:
                        print("UTR not found in narration")
                    
                    # gwalia_dict = {
                    #     "Gwalia Adani Shantigram": "Adani Shantigram",
                    #     "Gwalia Alfa one mall vastrapur": "Alpha One",
                    #     "Gwalia Bapunagar": "Bapu Nagar",
                    #     "Gwalia Sweets Bhavnagar": "Bhavnagar",
                    #     "Gwalia bopal ring road": "Bopal",
                    #     "Gwalia chandkheda": "Chandkheda",
                    #     "Gwal Bhog": "Gwalbhog Tapovan",
                    #     "Gwalia Maninagar": "Mani Nagar",
                    #     "Gwalia Cafe Sindhu Bhavan": "Mann Cafe",
                    #     "Gwal Bhog Sindhu Bhavan": "Mann Gwalbhog",
                    #     "Gwalia Sweets Maple": "Mapple Tree",
                    #     "Gwalia new cloth market": "New Cloth Market",
                    #     "Gwalia Sweets Nikol": "Nikol",
                    #     "Gwalia Restaurant Nikol": "Nikol Gwalbhog",
                    #     "Gwalia Prahladnagar": "Prahlad Nagar",
                    #     "Gwalia Sweets South Bopal": "Purani Delhi S.Bopal",
                    #     "Gwalia Sweets Sanand": "Sanand New",
                    #     "Gwalia Sarnagpur Botad": "Sarangpur Hanumanji",
                    #     "Gwalia Sardarnagar": "Sardarnagar",
                    #     "Gwalia sargasan": "Sargasan",
                    #     "Gwalia shahibaug": "Shahibagh",
                    #     "Gwalia Sweets Stadium": "Stadium",
                    #     "Gwalia Sweets Gota": "Sweet Factory",
                    #     "Gwalia Baklawa": "Topnotch",
                    #     "Gwalia Vadodara": "Vadodara",
                    #     "Gwalia Vanakkam Palladium Mall": "Vanakam Peladium Mall",
                    #     "Gwalia Vanakkam Chandkheda": "Vanakam Tapovan",
                    #     "Gwalia vanakkam prahladnagar": "Vanakkam",
                    #     "Gwalia Vastrapur": "Vastrapur",
                    #     "Gwalia Festival office 2": "Vastrapur Office"
                    # }
                    
                    # Load the key-value pairs into a dictionary
                    gwalia_dict = {}
                    with open(r".\config\gwaliaBharatPeConfig.txt", "r") as file:
                        for line in file:
                            if line.strip():  # Skip empty lines
                                key, value = line.strip().split(":", 1)  # Split on the first colon
                                gwalia_dict[key.strip()] = value.strip()
                    
                    # base_path = r"data\test_gwalia\BOB\input_files\BharatPe"
                    base_path = r"data\gwalia\BOB\input_files\BharatPe"
                    os.makedirs(base_path, exist_ok=True)
                    today_str = datetime.today().strftime('%d_%m_%Y')
                    for item in os.listdir(base_path):
                        full_path = os.path.join(base_path, item)
                        if os.path.isdir(full_path) and item == today_str:
                            # print(f"Today's folder found: {full_path}")
                            if os.listdir(full_path):
                                # Get all CSV files
                                csv_files = [f for f in os.listdir(full_path) if f.endswith('.csv')]
                                if csv_files:
                                    # Sort files based on timestamp part in the filename
                                    csv_files.sort(
                                        key=lambda name: datetime.strptime(
                                            '_'.join(name.replace('.csv', '').split('_')[-6:]), "%d_%m_%Y_%H_%M_%S"
                                        ),
                                        reverse=True
                                    )
                                    latest_csv = csv_files[0]
                                    latest_csv_path = os.path.join(full_path, latest_csv)
                                    # print(f"Reading latest CSV: {latest_csv_path}")
                                    df = pd.read_csv(latest_csv_path, encoding='latin-1')
                                    df.columns = df.columns.str.strip()

                                    df["Bank UTR ID"] = df["Bank UTR ID"].astype(str).str.strip().str.upper()
                                    df["Store Name"] = df["Store Name"].astype(str).str.strip()
                                    df["Status"] = df["Status"].astype(str).str.strip().str.upper()
                                    # Check if UTR exists in the dataframe
                                    if utr in df["Bank UTR ID"].values:
                                        match_index = df[df["Bank UTR ID"] == utr].index[0]  # First match
                                        store_name = df.loc[match_index, "Store Name"]
                                        status = df.loc[match_index, "Status"]
                                        
                                        if status == "SUCCESS":
                                            strCostCenter = gwalia_dict.get(store_name)
                                            if strCostCenter:
                                                # print(f"Cost Center: {strCostCenter}")
                                                pass
                                            else:
                                                print(f"Store name '{store_name}' not found in dictionary.")
                                        else:
                                            print(f"Status for UTR {utr} is not SUCCESS (Status: {status})")
                                    else:
                                        print(f"UTR {utr} not found in the CSV file.")
                                else:
                                    print("No CSV files found in today's folder.")
                        else:
                            print("Today's folder not found.")
                            
                    if strCostCenter:
                        ledger_entry_1 = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                        ET.SubElement(ledger_entry_1, "LEDGERNAME").text = "Bharatpe Merchant-QRCODE"

                        isDeemedPos_1 = "Yes" if first_side == "Dr" else "No"
                        signed_amount_1 = -amount if first_side == "Dr" else amount
                        ET.SubElement(ledger_entry_1, "ISDEEMEDPOSITIVE").text = isDeemedPos_1
                        ET.SubElement(ledger_entry_1, "AMOUNT").text = str(signed_amount_1)
                        ET.SubElement(ledger_entry_1, "COSTCENTRENAME").text = strCostCenter
                        
                        # Adding CATEGORYALLOCATIONS block
                        cat_alloc = ET.SubElement(ledger_entry_1, "CATEGORYALLOCATIONS.LIST")
                        ET.SubElement(cat_alloc, "CATEGORY").text = "Primary Cost Category"
                        ET.SubElement(cat_alloc, "ISDEEMEDPOSITIVE").text = "No"

                        cost_alloc = ET.SubElement(cat_alloc, "COSTCENTREALLOCATIONS.LIST")
                        ET.SubElement(cost_alloc, "NAME").text = strCostCenter
                        ET.SubElement(cost_alloc, "AMOUNT").text = str(signed_amount_1)
                        # line2 (bank ledger)
                        ledger_entry_2 = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                        ET.SubElement(ledger_entry_2, "LEDGERNAME").text = self.strTallyBankName

                        isDeemedPos_2 = "Yes" if second_side == "Dr" else "No"
                        signed_amount_2 = -amount if second_side == "Dr" else amount
                        ET.SubElement(ledger_entry_2, "ISDEEMEDPOSITIVE").text = isDeemedPos_2
                        ET.SubElement(ledger_entry_2, "AMOUNT").text = str(signed_amount_2)
                    else:
                        ledger_entry_1 = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                        ET.SubElement(ledger_entry_1, "LEDGERNAME").text = "Bharat Pe -Xyz"

                        isDeemedPos_1 = "Yes" if first_side == "Dr" else "No"
                        signed_amount_1 = -amount if first_side == "Dr" else amount
                        ET.SubElement(ledger_entry_1, "ISDEEMEDPOSITIVE").text = isDeemedPos_1
                        ET.SubElement(ledger_entry_1, "AMOUNT").text = str(signed_amount_1)
                        ET.SubElement(ledger_entry_1, "COSTCENTRENAME").text = strCostCenter
                        # line2 (bank ledger)
                        ledger_entry_2 = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                        ET.SubElement(ledger_entry_2, "LEDGERNAME").text = self.strTallyBankName

                        isDeemedPos_2 = "Yes" if second_side == "Dr" else "No"
                        signed_amount_2 = -amount if second_side == "Dr" else amount
                        ET.SubElement(ledger_entry_2, "ISDEEMEDPOSITIVE").text = isDeemedPos_2
                        ET.SubElement(ledger_entry_2, "AMOUNT").text = str(signed_amount_2)
                        
                else:
                    # line1 (predicted ledger)
                    ledger_entry_1 = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_entry_1, "LEDGERNAME").text = strLedgerPred

                    isDeemedPos_1 = "Yes" if first_side == "Dr" else "No"
                    signed_amount_1 = -amount if first_side == "Dr" else amount
                    ET.SubElement(ledger_entry_1, "ISDEEMEDPOSITIVE").text = isDeemedPos_1
                    ET.SubElement(ledger_entry_1, "AMOUNT").text = str(signed_amount_1)

                    # line2 (bank ledger)
                    ledger_entry_2 = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_entry_2, "LEDGERNAME").text = self.strTallyBankName

                    isDeemedPos_2 = "Yes" if second_side == "Dr" else "No"
                    signed_amount_2 = -amount if second_side == "Dr" else amount
                    ET.SubElement(ledger_entry_2, "ISDEEMEDPOSITIVE").text = isDeemedPos_2
                    ET.SubElement(ledger_entry_2, "AMOUNT").text = str(signed_amount_2)

                intVoucherNo += 1

            # finalize
            # xml_file_name = "transactions.xml"
            # ET.ElementTree(envelope).write(xml_file_name, encoding="utf-8", xml_declaration=True)
            return envelope

        except Exception as e:
            strTrace = traceback.format_exc()
            logEvent(logger, f"Error in MCreateTallyXML: {strTrace}", "error")
            if bDebug:
                print(f"[Debug] MCreateTallyXML error -> {strTrace}")
            return ""
        
class CPostProcessVIS(CPostProcess):
    """
    Custom processing logic for Parag Traders bank statements.
    """
    
    def __init__(self, dfInput, strBankName, dictBankSpec, strTallyBankName):
        super().__init__(dfInput, strBankName, dictBankSpec, strTallyBankName)
        # Initialize a counter for the voucher number
        self._voucher_counter = 1  # Initial voucher number
        self._transaction_counter = 0
        
    def MCreateNarration(self, row):
        """
        Custom narration logic for VIS.
        """
        return row.get(self.strDescription, "")

    def MCreateVoucherNo(self, row):
        """
        Custom Vch No. logic for VIS.
        """
        self._voucher_counter += 1  # Increment for each transaction processed

        return str(self._voucher_counter)

def save_html_report(metrics, file_path="report.html"):
    """
    Generates an HTML report and saves it as a file.

    Parameters:
        metrics (dict): Dictionary containing processing details.
        file_path (str): Path where the HTML file will be saved.
    
    Returns:
        str: File path of the saved HTML report.
    """
    if isinstance(metrics["Start Date"], str):
        metrics["Start Date"] = datetime.strptime(metrics["Start Date"], "%Y-%m-%d %H:%M:%S")

    if isinstance(metrics["End Date"], str):
        metrics["End Date"] = datetime.strptime(metrics["End Date"], "%Y-%m-%d %H:%M:%S")
        
    # Store properly formatted strings
    metrics["Start Date Formatted"] = metrics["Start Date"].strftime("%d/%m/%Y")  # DD/MM/YYYY
    metrics["Start Time Formatted"] = metrics["Start Date"].strftime("%I:%M:%S %p")  # HH:MM:SS AM/PM

    metrics["End Date Formatted"] = metrics["End Date"].strftime("%d/%m/%Y")  # DD/MM/YYYY
    metrics["End Time Formatted"] = metrics["End Date"].strftime("%I:%M:%S %p")  # HH:MM:SS AM/PM
    
    html_content = f"""
    <html>
    <head>
        <style>
            body {{
                font-family: Arial, sans-serif;
                background-color: #f4f4f4;
                padding: 20px;
            }}
            .container {{
                max-width: 800px;
                margin: auto;
                padding: 20px;
                border: 1px solid #ddd;
                border-radius: 8px;
                background-color: white;
                box-shadow: 0px 4px 6px rgba(0, 0, 0, 0.1);
                text-align: left;
            }}
            h2 {{
                text-align: center;
                color: #2c3e50;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 15px;
            }}
            th, td {{
                border: 1px solid #ddd;
                padding: 8px;
                text-align: center;
            }}
            th {{
                background-color: #3498db;
                color: white;
            }}
            .footer {{
                margin-top: 20px;
                font-size: 14px;
                color: #555;
                text-align: center;
            }}
            .date-time {{
            display: block;
            white-space: nowrap;
        }}
            
        </style>
    </head>
    <body>
        <div class="container">
            <h2>Bank Statements - Tally Posting Report for {metrics['CustomerName']}</h2>
            <p><strong>Date:</strong> {today_date}</p>
            <p>Hello, {metrics['CustomerName']}</p>
            <p>Your file <strong>{metrics['Bank Statement File Name']}</strong> has been successfully processed. Below are the details:</p>
            <h3>Performance Summary</h3>
            <table>
                <tr>
                    <th>S.No</th>
                    <th>File Name</th>
                    <th>Start Date and Time</th>
                    <th>End Date and TIme</th>
                    <th>Total Transactions</th>
                    <th>Predicted Transactions</th>
                    <th>Suspense Transactions</th>
                    <th>AccuVelocity Comments</th>
                </tr>
                <tr>
                    <td>1</td>
                    <td>{metrics['Bank Statement File Name']}</td>
                    <td>
                        <span class="date-time">{metrics['Start Date Formatted']}</span>
                        <span class="date-time">{metrics['Start Time Formatted']}</span>
                    </td>
                    <td>
                        <span class="date-time">{metrics['End Date Formatted']}</span>
                        <span class="date-time">{metrics['End Time Formatted']}</span>
                    </td>
                    <td>{metrics['Total No. of Transactions Found']}</td>
                    <td>{metrics['Total No. of Predicted Transactions']}</td>
                    <td>{metrics['Total No. of Suspense Transactions']}</td>
                    <td>{metrics['AccuVelocity Comments']}</td>
                </tr>
            </table>

            <h3>Table Details:</h3>
            <p><strong>Sr. No.:</strong> Serial number of each invoice.</p>
            <p><strong>File Name:</strong> Name of the processed bank statement file.</p>
            <p><strong>Start Date and Time:</strong> The starting date and time of transactions in the bank statement.</p>
            <p><strong>End Date and TIme:</strong> The ending date and time of transactions in the bank statement.</p>
            <p><strong>Total Transactions:</strong> Total number of transactions identified in the bank statement</p>
            <p><strong>Predicted Transactions:</strong> Number of transactions predicted using AI/ML models.</p>
            <p><strong>Suspense Transactions:</strong> Transactions that could not be matched to a known category (classified as suspense).</p>
            <p><strong>AccuVelocity Comments:</strong> Additional remarks or notes related to the statement processing.</p>

            <p class="footer">Regards,<br><strong>AccuVelocity Team</strong></p>

        </div>
    </body>
    </html>
    """

    # Save to file
    with open(file_path, "w", encoding="utf-8") as file:
        file.write(html_content)

    return file_path

class CPostProcessAbhinav(CPostProcess):
    """
    Custom processing logic for Parag Traders bank statements.
    """
    
    def __init__(self, dfInput, strBankName, dictBankSpec, strTallyBankName):
        super().__init__(dfInput, strBankName, dictBankSpec, strTallyBankName)

    def MCreateNarration(self, row, transaction_type):
        """
        Custom narration logic for Gwalia Sweets.
        """
        description = row.get(self.strDescription, "")
        if isinstance(description, tuple):
            description = " ".join(map(str, description))  # Convert tuple to string
        description = description.replace('(', '')
        description = description.replace(')', '')
        current_datetime = datetime.now().strftime("%d %B %Y %I:%M %p")  # e.g., "30 March 2025 01:31 PM"
        if transaction_type == "Payment":
            return f"AV-{description} : {current_datetime} (PAID AGAINST BILL)"
        else:
            return f"AV-{description} : {current_datetime}"
    
    def MCreateTallyXML(self, df: pd.DataFrame, strCompanyName: str, strCustomerName: str, bDebug: bool = False) -> str:
        """
        Purpose : Convert the DataFrame to Tally-compatible XML format using 
                the same dynamic approach for Payment/Receipt logic, 
                plus the SGST+CGST special case.

        Inputs  :
            df            : DataFrame with final ledger predictions
            strCompanyName: The Tally company name to embed in XML

        Output  :
            Path to the generated XML file (e.g. "transactions.xml")
        """
        try:
            envelope = ET.Element("ENVELOPE")
            header = ET.SubElement(envelope, "HEADER")
            ET.SubElement(header, "VERSION").text = "5"
            ET.SubElement(header, "TALLYREQUEST").text = "Import"
            ET.SubElement(header, "TYPE").text = "Data"
            ET.SubElement(header, "ID").text = "Vouchers"

            body = ET.SubElement(envelope, "BODY")
            desc = ET.SubElement(body, "DESC")
            static_vars = ET.SubElement(desc, "STATICVARIABLES")
            ET.SubElement(static_vars, "SVCURRENTCOMPANY").text = strCustomerName

            data = ET.SubElement(body, "DATA")
            tally_msg = ET.SubElement(data, "TALLYMESSAGE")

            intVoucherNo = 1
            for idx, row in df.iterrows():
                # gather dynamic details
                (amount, transaction_type, first_side, second_side) = self._MGetTransactionDetails(row)
                strLedgerPred = row.get("Tally Ledger Predicted (ML)", "Suspense")
                voucher_type_name = "Contra" if strLedgerPred.lower() == "cash" else transaction_type

                # create <VOUCHER>
                voucher = ET.SubElement(tally_msg, "VOUCHER")

                # date self.strDate
                dt_obj = pd.to_datetime(
                    #row.get("Txn Date") or row.get("Transaction Date"), 
                    row.get(self.strDate),
                    dayfirst=True, 
                    errors='coerce'
                )
                dt_str = dt_obj.strftime("%Y%m%d") if not pd.isna(dt_obj) else ""

                # basic voucher fields
                ET.SubElement(voucher, "DATE").text = dt_str
                #ET.SubElement(voucher, "NARRATION").text = row.get("Description") or row.get("Transaction Remarks", "")
                ET.SubElement(voucher, "NARRATION").text = self.MCreateNarration(row,transaction_type)
                ET.SubElement(voucher, "VOUCHERTYPENAME").text = voucher_type_name
                ET.SubElement(voucher, "NUMBERINGSTYLE").text = "Auto Retain"
                ET.SubElement(voucher, "PERSISTEDVIEW").text = "Accounting Voucher View"
                
                # Loading Contractors File
                # TODO Add dynamic path of contractor file
                lsContractorName = self.MLoadContractorList(r"config\AbhinavTDSContractorList.txt")
                signed_amount_2 = None
                if strLedgerPred in lsContractorName:

                    # Gross up amount to include 1% TDS
                    gross_amount = round(amount * 100 / 99)
                    iTDS = gross_amount - amount  # TDS is 1%

                    # Entry 1: Contractor Ledger (Full amount incl. TDS)
                    ledger_entry_1 = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_entry_1, "LEDGERNAME").text = strLedgerPred

                    isDeemedPos_1 = "Yes" if first_side == "Dr" else "No"
                    signed_amount_1 = -gross_amount if first_side == "Dr" else gross_amount
                    ET.SubElement(ledger_entry_1, "ISDEEMEDPOSITIVE").text = isDeemedPos_1
                    ET.SubElement(ledger_entry_1, "AMOUNT").text = str(signed_amount_1)

                    # Entry 2: Bank Ledger (only amount actually paid, i.e. excluding TDS)
                    ledger_entry_2 = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_entry_2, "LEDGERNAME").text = self.strTallyBankName

                    isDeemedPos_2 = "Yes" if second_side == "Dr" else "No"
                    signed_amount_2 = -amount if second_side == "Dr" else amount
                    ET.SubElement(ledger_entry_2, "ISDEEMEDPOSITIVE").text = isDeemedPos_2
                    ET.SubElement(ledger_entry_2, "AMOUNT").text = str(signed_amount_2)

                    # Entry 3: TDS Ledger (1% withheld)
                    ledger_tds = ET.SubElement(voucher, "ALLLEDGERENTRIES.LIST")
                    ET.SubElement(ledger_tds, "LEDGERNAME").text = "T.D.S.Payable Section 194 C"
                    ET.SubElement(ledger_tds, "AMOUNT").text = str(iTDS)

                else:
                    # line1 (predicted ledger)
                    ledger_entry_1 = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_entry_1, "LEDGERNAME").text = strLedgerPred

                    isDeemedPos_1 = "Yes" if first_side == "Dr" else "No"
                    signed_amount_1 = -amount if first_side == "Dr" else amount
                    ET.SubElement(ledger_entry_1, "ISDEEMEDPOSITIVE").text = isDeemedPos_1
                    ET.SubElement(ledger_entry_1, "AMOUNT").text = str(signed_amount_1)
                    if row.get('Tally Ledger Predicted (ML)') == "Suspense A/c.":
                        ET.SubElement(ledger_entry_1, "NARRATION").text = str(row.get(self.strDescription)).strip().split('/')[-1] if isinstance(row.get(self.strDescription), str) and '/' in row.get(self.strDescription) else None

                    # line2 (bank ledger)
                    ledger_entry_2 = ET.SubElement(voucher, "LEDGERENTRIES.LIST")
                    ET.SubElement(ledger_entry_2, "LEDGERNAME").text = self.strTallyBankName

                    isDeemedPos_2 = "Yes" if second_side == "Dr" else "No"
                    signed_amount_2 = -amount if second_side == "Dr" else amount
                    ET.SubElement(ledger_entry_2, "ISDEEMEDPOSITIVE").text = isDeemedPos_2
                    ET.SubElement(ledger_entry_2, "AMOUNT").text = str(signed_amount_2)
                    

                intVoucherNo += 1
                
                # TODO ADD Inst Number E-PAYMENT
                bank_alloaction = ET.SubElement(ledger_entry_2, "BANKALLOCATIONS.LIST")
                ET.SubElement(bank_alloaction, "TRANSACTIONTYPE").text = "Inter Bank Transfer"
                ET.SubElement(bank_alloaction, "PAYMENTFAVOURING").text = strLedgerPred
                ET.SubElement(bank_alloaction, "INSTRUMENTNUMBER").text = "E-PAYMENT"
                ET.SubElement(bank_alloaction, "BANKPARTYNAME").text = strLedgerPred
                ET.SubElement(bank_alloaction, "AMOUNT").text = str(signed_amount_2)

            # finalize
            # xml_file_name = "transactions.xml"
            # ET.ElementTree(envelope).write(xml_file_name, encoding="utf-8", xml_declaration=True)
            return envelope

        except Exception as e:
            strTrace = traceback.format_exc()
            logEvent(logger, f"Error in MCreateTallyXML: {strTrace}", "error")
            if bDebug:
                print(f"[Debug] MCreateTallyXML error -> {strTrace}")
            return ""
    
    def MConvertToTallyExcel(self, 
                            df: pd.DataFrame, 
                            bDebug: bool = False) -> pd.DataFrame:
        """
        Purpose : Dynamically convert the DataFrame to Tally Excel format using 
                the `_MGetTransactionDetails()` method.

        Inputs  :
            df      : DataFrame with your final ledger predictions, etc.
            bDebug  : Debug flag for printing errors

        Output  : 
            A DataFrame that is Tally-friendly, e.g. with columns:
                - Voucher Date
                - Voucher Type Name
                - Voucher Number
                - Ledger Name
                - Ledger Amount
                - Ledger Amount Dr/Cr
                - Voucher Narration
        """
        ledger_entries = []

        try:
            for index, transaction in df.iterrows():
                # 1) get dynamic info
                (amount, transaction_type, first_side, second_side) = self._MGetTransactionDetails(transaction)

                # 2) check if it's "Contra" or normal
                strLedgerPred = transaction.get("Tally Ledger Predicted (ML)", "Suspense")
                voucher_type_name = "Contra" if strLedgerPred.lower() == "cash" else transaction_type

                # 3) Handle SGST+CGST as a special case
                if strLedgerPred == "(as per details) SGST + CGST":
                    half_amount = amount / 2
                    cgst_entry = {  
                        "Voucher Date": transaction.get(self.strDate),
                        "Voucher Type Name": voucher_type_name,
                        "Voucher Number": self.MCreateVoucherNo(transaction),
                        "Ledger Name": "CGST",
                        "Ledger Amount": half_amount,
                        "Ledger Amount Dr/Cr": "Dr",
                        "Voucher Narration": self.MCreateNarration(transaction)
                    }
                    sgst_entry = {
                        "Voucher Date": transaction.get(self.strDate),
                        "Voucher Type Name": voucher_type_name,
                        "Voucher Number": self.MCreateVoucherNo(transaction),
                        "Ledger Name": "SGST",
                        "Ledger Amount": half_amount,
                        "Ledger Amount Dr/Cr": "Dr",
                        "Voucher Narration": self.MCreateNarration(transaction)
                    }
                    bank_entry = {
                        "Voucher Date": transaction.get(self.strDate),
                        "Voucher Type Name": voucher_type_name,
                        "Voucher Number": self.MCreateVoucherNo(transaction),
                        "Ledger Name": self.strTallyBankName,
                        "Ledger Amount": amount,
                        "Ledger Amount Dr/Cr": "Cr",
                        "Voucher Narration": self.MCreateNarration(transaction)
                    }
                    ledger_entries.extend([cgst_entry, sgst_entry, bank_entry])

                else:
                    # normal double-entry lines
                    # line 1: predicted ledger
                    ledger_entries.append({
                        "Voucher Date": transaction.get(self.strDate),
                        "Voucher Type Name": voucher_type_name,
                        "Voucher Number": self.MCreateVoucherNo(transaction),
                        "Ledger Name": strLedgerPred,
                        "Ledger Amount": amount,
                        "Ledger Amount Dr/Cr": first_side,
                        "Voucher Narration": self.MCreateNarration(transaction,transaction_type)
                    })
                    # line 2: bank ledger
                    ledger_entries.append({
                        "Voucher Date": transaction.get(self.strDate),
                        "Voucher Type Name": voucher_type_name,
                        "Voucher Number": self.MCreateVoucherNo(transaction),
                        "Ledger Name": self.strTallyBankName,
                        "Ledger Amount": amount,
                        "Ledger Amount Dr/Cr": second_side,
                        "Voucher Narration": self.MCreateNarration(transaction,transaction_type)
                    })

            # Convert the collected entries to a DataFrame
            ledger_df = pd.DataFrame(ledger_entries)

            # Format the date
            #ledger_df["Voucher Date"] = pd.to_datetime(
            ledger_df["Voucher Date"] = pd.to_datetime(
                ledger_df["Voucher Date"], 
                dayfirst=True, 
                errors='coerce'
            ).dt.strftime('%d-%m-%Y')

            return ledger_df

        except Exception as e:
            strTraceback = traceback.format_exc()
            logEvent(logger, f"Error in MConvertToTallyExcel: {strTraceback}", "error")
            if bDebug:
                print(f"[Debug] MConvertToTallyExcel error: {strTraceback}")
            return pd.DataFrame()
    
    def MLoadContractorList(self,strFilePath: str):
        """
            Loads names from a text file into a set for fast lookup.

            Args:
                file_path (str): Path to the text file.
                case_insensitive (bool): If True, converts all names to lowercase.

            Returns:
                Set[str]: A set containing all names from the file.
        """
        try:
            with open(strFilePath, 'r', encoding='utf-8') as file:
                return [line.strip() for line in file]
        except FileNotFoundError:
            print(f"Error: File not found - {strFilePath}")
            return set()
        except Exception as e:
            print(f"Unexpected error while loading names: {e}")
            return set()

def filter_tally_data(df1: pd.DataFrame,
                    suspense_keywords_middle):
    # Extract required columns
    
    df2 = pd.read_excel(os.path.abspath(r"config\gwalia_all_bob_card_list.xlsx"))
    df2_filtered = df2[['Bob_Card_Values']]
    df1 = df1.dropna(subset=['NARRATION'])

    df2_filtered = df2_filtered.dropna(subset=['Bob_Card_Values'])  # Drop actual NaNs
    df2_filtered = df2_filtered[~df2_filtered['Bob_Card_Values'].astype(str).str.strip().str.lower().isin(['na', 'nan'])]  # Remove text "NA", "Na", "nan"
    df2_filtered = df2_filtered[df2_filtered['Bob_Card_Values'].apply(lambda x: isinstance(x, str))]  # Keep only string values
    

    df2_filtered = df2_filtered[df2_filtered['Bob_Card_Values'].str.lower().str.startswith('bob card')]
    
    # Normalize Bob Card values by extracting only numeric characters
    df2_filtered['Normalized_Bob_Card'] = df2_filtered['Bob_Card_Values'].str.replace(r'\D', '', regex=True)
    bob_card_values = df2_filtered[['Bob_Card_Values', 'Normalized_Bob_Card']].values.tolist()
    
    # Function to extract the 5-digit number between slashes in narration
    def extract_5_digit_number(narration):
        matches = re.findall(r'/(?P<number>\d{5,})/', narration)
        return matches[-1] if matches else None  # Get the last 5-digit match
    
    for index, row in df1.iterrows():
        
        narration = str(row['NARRATION']).strip().replace('\n', ' ')  # Replace line breaks with spaces
        narration_lower = narration.lower()  # Convert to lowercase for case-insensitive search
        
        # Update the cleaned narration back to the dataframe
        df1.at[index, 'NARRATION'] = narration

        if str(row['NARRATION']).strip().endswith("BOBCARD LIMITE"):
            # last_5_digits = extract_5_digit_number(row['NARRATION'])
            # if last_5_digits:
            #     matching_card = next((card[0] for card in bob_card_values if card[1][-5:] == last_5_digits), None)
            #     if matching_card:
            #         df1.at[index, 'Tally Ledger Predicted (ML)'] = f'(as per details) {matching_card} | Card Machine Exp.'
            #         df1.at[index, 'Confidence Score (ML)'] = 1.0  # Full confidence
            #         df1.at[index, "H1 Ledger"] = f'(as per details) {matching_card} | Card Machine Exp.'
            #         df1.at[index, "H1 Confidence"] = 1.0
            #         df1.at[index, "H2 Ledger"] = None
            #         df1.at[index, "H2 Confidence"] = None
            #         df1.at[index, "H3 Ledger"] = None
            #         df1.at[index, "H3 Confidence"] = None
            #     else:
            #         df1.at[index, 'Tally Ledger Predicted (ML)'] = f'Xyz'
            #         df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
            #         df1.at[index, "H2 Ledger"] = None
            #         df1.at[index, "H2 Confidence"] = None
            #         df1.at[index, "H3 Ledger"] = None
            #         df1.at[index, "H3 Confidence"] = None
            df1.at[index, 'Tally Ledger Predicted (ML)'] = f'B O B CARD PAYMENT  - XYZ'
            df1.at[index, 'Confidence Score (ML)'] = 1.0  # No confidence
            df1.at[index, "H1 Ledger"] = 'B O B CARD PAYMENT  - XYZ'
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
                    
        # elif any(str(row['NARRATION']).strip().endswith(vendor) for vendor in suspense_vendors_ending):
        #     df1.at[index, 'Tally Ledger Predicted (ML)'] = "Xyz"
        #     df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
        #     df1.at[index, "H1 Ledger"] = 'Xyz'
        #     df1.at[index, "H1 Confidence"] = 0.0
        #     df1.at[index, "H2 Ledger"] = None
        #     df1.at[index, "H2 Confidence"] = None
        #     df1.at[index, "H3 Ledger"] = None
        #     df1.at[index, "H3 Confidence"] = None
        # suspense
        elif any(vendor.lower() in str(row['NARRATION']).strip().lower() for vendor in suspense_keywords_middle):  # Check if any keyword exists
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Xyz"
            df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
            df1.at[index, "H1 Ledger"] = 'Xyz'
            df1.at[index, "H1 Confidence"] = 0.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "ZOMATO LIMITED" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Zomato Ltd"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Zomato Ltd"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "BUNDL TECHNOLOGIES PRIVATE L" in str(row['NARRATION']).strip().upper() or "BUNDL TECHNOLOGIES" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "BTPL - All-Vishal"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "BTPL - All-Vishal"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "SWIGGY LIMITED" in str(row['NARRATION']).strip().upper() or "SWIGGYLIMITED" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "BTPL - All-Vishal"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "BTPL - All-Vishal"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "ADANIENERGY" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "(as per details) ADANI ENERGY + 4.72 Bank Charges"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "(as per details) ADANI ENERGY + 4.72 Bank Charges"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "AMERICAN EXPRESS BANKING" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "American Express"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "American Express"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "DIVYA DAIRY" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Divya Dairy"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Divya Dairy"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "SHUBHAM PRODUCTS" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Shubham Products"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Shubham Products"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
        
        elif "SHRI PARSHWA" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Shri Parshwa Enterprise"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Shri Parshwa Enterprise"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "SHRI PARSHWA" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Shri Parshwa Enterprise"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Shri Parshwa Enterprise"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "CHARGES FOR" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Bank Charges"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Bank Charges"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "CHARGES FOR" in str(row['NARRATION']).strip().upper() or "INWARD RETURN" in str(row['NARRATION']).strip().upper() or "OUTWARD RETURN" in str(row['NARRATION']).strip().upper() or "DD CANCELLATION CHARGES" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Bank Charges"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Bank Charges"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None    
            
        elif "ISHWAR TRADING" in str(row['NARRATION']).strip().upper() :
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Ishwar Trading Co."
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Ishwar Trading Co."
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "NAKODA TRADING" in str(row['NARRATION']).strip().upper() :
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Nakoda Trading"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Nakoda Trading"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "AVENUE SUPERMARTS" in str(row['NARRATION']).strip().upper() :
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Avenue Supermarts Ltd. - ASL DC"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Avenue Supermarts Ltd. - ASL DC"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
        
        elif "SHREE DUTTKRUPA" in str(row['NARRATION']).strip().upper() :
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Shree Duttkrupa Lamination"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Shree Duttkrupa Lamination"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "SHEEBA DAIRY" in str(row['NARRATION']).strip().upper() :
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Sheeba Dairy"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Sheeba Dairy"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "GOPAL BHAVARLAL" in str(row['NARRATION']).strip().upper() :
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Gopal Bhavarlal Samariya"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Gopal Bhavarlal Samariya"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "MANMOHAN BESAN MILL" in str(row['NARRATION']).strip().upper() :
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Manmohan Besan Mill Pvt.Ltd."
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Manmohan Besan Mill Pvt.Ltd."
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "WESTERN PROTEINS" in str(row['NARRATION']).strip().upper() :
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Western Proteins"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Western Proteins"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
        
        elif "CHECKMATE FACILITY" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Checkmate Facility and Electronic Solutions Pvt Ltd"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Checkmate Facility and Electronic Solutions Pvt Ltd"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "UGVCL" in str(row['NARRATION']).strip().upper() or "TORRENTPOWER" in str(row['NARRATION']).strip().upper() or "PGVCL" in str(row['NARRATION']).strip().upper() or "MGVCL" in str(row['NARRATION']).strip().upper() or "TORRENT POWER" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Xyz"
            df1.at[index, 'Confidence Score (ML)'] = 0.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Xyz"
            df1.at[index, "H1 Confidence"] = 0.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "RESILIENT INNOVATIONS" in str(row['NARRATION']).strip().upper() or  \
                    "RESILIENTINNOVA" in str(row['NARRATION']).strip().upper() or \
                    "BHARATPEPPG" in str(row['NARRATION']).strip().upper() or \
                    "BHARAT PE" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Bharatpe Merchant-QRCODE"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Bharatpe Merchant-QRCODE"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
        
        
        elif "12CLUB@YESBANK" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Bharat Pe -Xyz"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Bharat Pe -Xyz"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif str(row['NARRATION']).strip() == "CASH" or str(row['NARRATION']).strip() == "BY CASH":  # If narration is exactly "CASH" or "BY CASH"
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "CASH"
            df1.at[index, 'Confidence Score (ML)'] = 1.0  # Full confidence
            df1.at[index, "H1 Ledger"] = "CASH"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "CHARGES FOR PORD" in str(row['NARRATION']).strip().upper() or "CHG CASH HANDLING" in str(row['NARRATION']).strip().upper() or "CHARGES FOR :" in str(row['NARRATION']).strip().upper():  
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Bank Charges"
            df1.at[index, 'Confidence Score (ML)'] = 1.0  # Full confidence
            df1.at[index, "H1 Ledger"] = "Bank Charges"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif str(row['NARRATION']).strip().startswith("EBANK:SELF/"):  # If narration is exactly "CASH" or "BY CASH"
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "BOB - 30370400000254 (OD A/C)"
            df1.at[index, 'Confidence Score (ML)'] = 1.0  # Full confidence
            df1.at[index, "H1 Ledger"] = "BOB - 30370400000254 (OD A/C)"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "PLUXEE IND" in str(row['NARRATION']).strip().upper():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Pluxee Ind Pvt Ltd (Sodexo)"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Pluxee Ind Pvt Ltd (Sodexo)"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600000864" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "BOB A/C 30370600000864"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "BOB A/C 30370600000864"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600001505" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "B.O.B A/C 30370600001505 (2.80 )"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "B.O.B A/C 30370600001505 (2.80 )"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600001792" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "B.O.B A/C 30370600001792 (2.65)"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "B.O.B A/C 30370600001792 (2.65)"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600002665" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "BOB -  30370600002665"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "BOB -  30370600002665"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600000875" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "BOB - Vehical Loan  (7.20 Lacs) 30370600000875"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "BOB - Vehical Loan  (7.20 Lacs) 30370600000875"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600000875" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "BOB - Vehical Loan  (7.20 Lacs) 30370600000875"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "BOB - Vehical Loan  (7.20 Lacs) 30370600000875"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600001833" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Bob Loan Maruti Super Carry 30370600001833"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Bob Loan Maruti Super Carry 30370600001833"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600001833" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Bob Loan Maruti Super Carry 30370600001833"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Bob Loan Maruti Super Carry 30370600001833"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600001834" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Bob Loan Maruti Super Carry 30370600001834"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Bob Loan Maruti Super Carry 30370600001834"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600001835" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Bob Loan Maruti Super Carry 30370600001835"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Bob Loan Maruti Super Carry 30370600001835"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600001766" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Bob Mg Car Loan A/c 1766"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Bob Mg Car Loan A/c 1766"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600001727" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "BOB Pickup Loan 30370600001727"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "BOB Pickup Loan 30370600001727"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "Loan Recovery For30370600002450" in str(row['NARRATION']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "BOB Pickup Loan 30370600002450 (8.9lac )"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "BOB Pickup Loan 30370600002450 (8.9lac )"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "(as per details)" in row['Tally Ledger Predicted (ML)']:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Xyz"
            df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
            df1.at[index, "H1 Ledger"] = 'Xyz'
            df1.at[index, "H1 Confidence"] = 0.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        if df1.at[index, 'Confidence Score (ML)'] < 0.20:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Xyz"
            df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
            df1.at[index, "H1 Ledger"] = 'Xyz'
            df1.at[index, "H1 Confidence"] = 0.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
        
    return df1

def VISPostCleaningHDFC2732(df1: pd.DataFrame):
    
    df1 = df1.dropna(subset=['Narration'])
    
    for index, row in df1.iterrows():

        Narration = str(row['Narration']).strip()
        Narration_lower = Narration.lower()  # Convert to lowercase for case-insensitive search
        Narration_upper = Narration.upper()  # Convert to uppercase for case-insensitive search
        
        # Mapping logic
        if "CLOTH MARKET" in str(row['Narration']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "S New Cash"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "S New Cash"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif Narration.startswith("EPI-") and Narration.endswith("ESIC"):
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "ESIC_Payable"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "ESIC_Payable"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif Narration.startswith("EPI-"):
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "EPF_Payable"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "EPF_Payable"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif Narration.startswith("EMI") and "CHQ" in Narration:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Suspense"  # Temporary category
            df1.at[index, 'Confidence Score (ML)'] = 0.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Suspense"
            df1.at[index, "H1 Confidence"] = 0.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif Narration.endswith("VEDANSH INTNL SCHOOL A/C SENIOR NEW"):
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "HDFC BANK S NEW 3648"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "HDFC BANK S NEW 3648"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "SHREE MAHAVEER GAS" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "SHREE MAHAVEER GAS AGENCY"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "SHREE MAHAVEER GAS AGENCY"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif Narration.endswith("VEDANSH INTERNATIONAL SCHOOL AC JUNIOR 2"):
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "HDFC CURRENT (JUNIOR) A/C -7547"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "HDFC CURRENT (JUNIOR) A/C -7547"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif Narration.endswith("VIDHYARAMBH EDUCATION SOCIETY"):
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "HDFC SB A/c 9199"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "HDFC SB A/c 9199"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "KAMAL AGENCY" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Kamal Agency"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Kamal Agency"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "KHANDELWAL AGENCIES" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "KHANDEL WAL AGENCIES PVT LTD"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "KHANDEL WAL AGENCIES PVT LTD"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "POLICE WELFARE FILLING" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Police Welfare Filling Station"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Police Welfare Filling Station"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "ANAND NEKIYA" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Sai Traders Vegetables"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Sai Traders Vegetables"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "INSURANCE" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Insurance Expenses"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Insurance Expenses"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "SANGHI BROTHERS" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "SANGHI BROTHERS INDORE PVT. LTD."
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "SANGHI BROTHERS INDORE PVT. LTD."
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "PUJYA KELA DEV" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Pujya Keladevi Traders"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Pujya Keladevi Traders"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "ARIKA FOODS" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "SHREE ARIKA FOODS PVT LTD"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "SHREE ARIKA FOODS PVT LTD"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "SIDDI VINAYAK SUPERBAZAR" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "SIDDI VINAYAK SUPER BAZAR"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "SIDDI VINAYAK SUPER BAZAR"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "DEEPAK PRAJAPT" in Narration_upper or "DEEPAK PRAJAPAT" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Deepak Prajapat  Elecctrician (New Bld)"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Deepak Prajapat  Elecctrician (New Bld)"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "IDEAL ASR CORPORATION" in Narration_upper or "IDEALASR CORPORATION" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "IDEAL ASR CORPORATION"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "IDEAL ASR CORPORATION"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "MARV SECURITY SERVICES" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Marv Security Services"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Marv Security Services"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "RONAK RUDRA SECURITY" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "RONAK RUDRA SECURITY & MANAGEMENT SERVICES"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "RONAK RUDRA SECURITY & MANAGEMENT SERVICES"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "CHARGES" in Narration_upper or "CHGS" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "S Bank Charages"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "S Bank Charages"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "ADISHAKTI ENTERPRISES" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "ADISHAKTI INTERPRISES"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "ADISHAKTI INTERPRISES"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "RAHUL SINGHANIA" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Rahul Singhaniya"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Rahul Singhaniya"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "RAJENDRA SONI" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "RAJENDRA SONI"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "RAJENDRA SONI"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "MAHAVIR KIRANA STORE" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Mahaveer Kirana Stores"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Mahaveer Kirana Stores"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "TIRUPATI AGENCIES" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Tirupati Agencies"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Tirupati Agencies"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "VENKTESH DERI" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Vyankatesh Dairy & Namkeen"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Vyankatesh Dairy & Namkeen"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "AARYAN PATIDAR" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Aryan Patidar"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "Aryan Patidar"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "JITENDRA PATIDAR" in Narration_upper:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "JITENDRA PATIDAR"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "JITENDRA PATIDAR"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        if df1.at[index, 'Confidence Score (ML)'] < 0.20:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Suspense"
            df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
            df1.at[index, "H1 Ledger"] = 'Suspense'
            df1.at[index, "H1 Confidence"] = 0.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
        
    return df1

def VISPostCleaningHDFC3648(df1: pd.DataFrame):
    
    df1 = df1.dropna(subset=['Narration'])
    
    for index, row in df1.iterrows():

        Narration = str(row['Narration']).strip()
        Narration_lower = Narration.lower()  # Convert to lowercase for case-insensitive search
        Narration_upper = Narration.upper()  # Convert to uppercase for case-insensitive search
        
        # Mapping logic
        if "CASH DEPOSIT" in str(row['Narration']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "S New Cash"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "S New Cash"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None

        elif "50200015523852" in str(row['Narration']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "HDFC BANK J NEW 3852"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "HDFC BANK J NEW 3852"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "RET CHGS" in str(row['Narration']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "S Bank Charages"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "S Bank Charages"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None

        elif "50200024252732" in str(row['Narration']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "HDFC Currant A/c 2732"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "HDFC Currant A/c 2732"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None

        elif "50100207709199" in str(row['Narration']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "HDFC SB A/c 9199"
            df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
            df1.at[index, "H1 Ledger"] = "HDFC SB A/c 9199"
            df1.at[index, "H1 Confidence"] = 1.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
        
        else:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Suspense"
            df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
            df1.at[index, "H1 Ledger"] = 'Suspense'
            df1.at[index, "H1 Confidence"] = 0.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
        
    return df1

def AbhinavPostCleaning(df1: pd.DataFrame):    
    df1 = df1.dropna(subset=['Transaction Remarks'])
    
    for index, row in df1.iterrows():

        if "ULTRATECHCEMENT" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Ultratech Cement Ltd. (Cement)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Ultratech Cement Ltd. (Cement)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "ULTRATECHCEMENTS" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Ultratech Cement Ltd. (Cement)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Ultratech Cement Ltd. (Cement)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "ULTRATECHABLK" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Ultratech Cement Ltd. (Cement)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Ultratech Cement Ltd. (Cement)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None

        elif "CMS" in str(row['Transaction Remarks']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Suspense A/c."
            df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
            df1.at[index, "H1 Ledger"] = 'Xyz'
            df1.at[index, "H1 Confidence"] = 0.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "AIPL" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "ICICI Bank OD A/c."
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "ICICI Bank OD A/c."
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "AIPL717" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "ICICI Bank OD A/c."
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "ICICI Bank OD A/c."
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "TRFR FROM:ABHINAV INFRABUILD PVT LTD" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "ICICI Bank OD A/c."
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "ICICI Bank OD A/c."
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "ABHINAV INFRABU" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "ICICI Bank OD A/c."
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "ICICI Bank OD A/c."
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "HPCLDRIVETRACKP" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "HP Drive Track Plus Prepaid Card (Main)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "HP Drive Track Plus Prepaid Card (Main)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "SNEHILSONI" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Snehil Soni (Imprest)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Snehil Soni (Imprest)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "ANURAGSUREKA" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Anurag Sureka Current A/c"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Anurag Sureka Current A/c"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "ANURAG SUREKA" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Anurag Sureka Current A/c"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Anurag Sureka Current A/c"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "INDIANOILCORPOR" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Indian Oil Petro Card (Master Card)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Indian Oil Petro Card (Master Card)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "WONDER CEMENT LTD" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Anurag Sureka Current A/c"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Anurag Sureka Current A/c"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "WONDERCEMENTLTD" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Anurag Sureka Current A/c"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Anurag Sureka Current A/c"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "ARUNPATIDAR" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Arun Patidar (Imprest A/c)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Arun Patidar (Imprest A/c)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "NARSINGHMEENA" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Anurag Sureka Current A/c"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Anurag Sureka Current A/c"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "GNCHOUHARY" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "G.N.Chaudhary (Imprest)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "G.N.Chaudhary (Imprest)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "RAJESHWAGH" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Rajesh Wagh (Imprest A/c)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Rajesh Wagh (Imprest A/c)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "IMRANSOJAKIR" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Imran S/o.Jakir"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Imran S/o.Jakir"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "MUKESHSHARMA" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "MUKESH JANGID (ALL SITE)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "MUKESH JANGID (ALL SITE)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "SANJAYPATEL" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Security Deposit (Sanjay Patel)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Security Deposit (Sanjay Patel)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "MOHDNAJMUL" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Mohammad Najmul"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Mohammad Najmul"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "NEW ZEEL FASHION" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "New Zeel Fashionwear Pvt.Ltd."
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "New Zeel Fashionwear Pvt.Ltd."
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "MOSTAFAREHMAN" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Security Deposit (Mostafa Rahaman)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Security Deposit (Mostafa Rahaman)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "MOSTAFAREHMAN" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Security Deposit (Mostafa Rahaman)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Security Deposit (Mostafa Rahaman)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "ANILSHARMA" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Anil Sharma (ABLK)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Anil Sharma (ABLK)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "ANIL SHARMA" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Anil Sharma (ABLK)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Anil Sharma (ABLK)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "PARUSIGADA" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Paru Sigada"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Paru Sigada"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "JAYPRATAPSINGHJ" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "JayPratap Singh (Imprest A/c)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "JayPratap Singh (Imprest A/c)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "SAMAJULSEKH" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Samajul Shekh"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Samajul Shekh"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
            
        elif "RATANBATHAM" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Ratan Batham (ZFLB/ BPMV)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Ratan Batham (ZFLB/ BPMV)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "ARJUN/BKID0008836" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Arjun Singh (JSSL-TASV)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Arjun Singh (JSSL-TASV)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "BKID0008836/ARJUNJ" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Arjun Singh (JSSL-TASV)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Arjun Singh (JSSL-TASV)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "SUNILVISHWAKARM" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Sunil Vishwakarma (ANCP, GENO)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Sunil Vishwakarma (ANCP, GENO)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "SUNIL VISHWAKARMA" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Sunil Vishwakarma (ANCP, GENO)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Sunil Vishwakarma (ANCP, GENO)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "ALOKEMONDAL" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Aloke Mondal"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Aloke Mondal"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "KAMRAN" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Kamran Contractor"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Kamran Contractor"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "ANSHIKAFILLINGS" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Anshika Filling Station"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Anshika Filling Station"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "ANSHIKA FILLING STATION" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Anshika Filling Station"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Anshika Filling Station"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "ARJUN KUMAR SINGH" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Arjun Singh (RSPJ)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Arjun Singh (RSPJ)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "ARJUNSINGHCSLVR" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Arjun Singh (RSPJ)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Arjun Singh (RSPJ)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "SHRI STEEL TRADING CORPORATION" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Shree Steel Trading Corporation"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Shree Steel Trading Corporation"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "RAGHURAJ" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Raghuraj  Sinha"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Raghuraj  Sinha"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "VINOSKAILASH" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Vinod S/o.Kailash (ANCP)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Vinod S/o.Kailash (ANCP)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "RSCONSTRUCTION" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "R.S. Construction"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "R.S. Construction"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "R S CONSTRUCTION" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "R.S. Construction"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "R.S. Construction"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None

        elif "MUKESHSOBADAN" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Mukesh Nagbel (Badan)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Mukesh Nagbel (Badan)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "SANTOSHVERMAUBI" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Santosh Verma (Plumber Mix)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Santosh Verma (Plumber Mix)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "AJAYKUMARBAIDHY" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Ajay Kumar Baidhya (Imprest)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Ajay Kumar Baidhya (Imprest)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "AJAY KUMAR BAIDHYA" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Ajay Kumar Baidhya (Imprest)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Ajay Kumar Baidhya (Imprest)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "DADANRAM" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Dadanram (SDPL)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Dadanram (SDPL)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "KHUSHBU ENTERPRISES" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Khushbu Enterprises"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Khushbu Enterprises"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "KHUSHBUENTERPRI" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Khushbu Enterprises"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Khushbu Enterprises"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "MADHUSUDANPATID" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Madhusudan Patidar (Imprest)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Madhusudan Patidar (Imprest)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "MADHUSUDAN PATIDAR" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Madhusudan Patidar (Imprest)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Madhusudan Patidar (Imprest)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "SUDHIRBACHOOPRA" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Sudhir Kumar (Imprest A/c)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Sudhir Kumar (Imprest A/c)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "Associated Alcohols & Breweries Ltd.(ABLK PEB)" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Associated Alcohols & Breweries Ltd.(ABLK PEB)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Associated Alcohols & Breweries Ltd.(ABLK PEB)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "MILLENNIUM BABYCARES" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Millennium Babycares Pvt. Ltd."
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Millennium Babycares Pvt. Ltd."
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "MILLENNIUM BABY CARESPRIVATE LIMIT" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Millennium Babycares Pvt. Ltd."
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Millennium Babycares Pvt. Ltd."
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
                
        elif "SWETCHARANDAS" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Swet Charan Das"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Swet Charan Das"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "SWET CHARAN DAS" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Swet Charan Das"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Swet Charan Das"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "JAISHREERAMENTE" in str(row['Transaction Remarks']).strip():
                df1.at[index, 'Tally Ledger Predicted (ML)'] = "Jay Shree Ram Enterprises (Raghunath Verma)"
                df1.at[index, 'Confidence Score (ML)'] = 1.0 # Full confidence
                df1.at[index, "H1 Ledger"] = "Jay Shree Ram Enterprises (Raghunath Verma)"
                df1.at[index, "H1 Confidence"] = 1.0
                df1.at[index, "H2 Ledger"] = None
                df1.at[index, "H2 Confidence"] = None
                df1.at[index, "H3 Ledger"] = None
                df1.at[index, "H3 Confidence"] = None
        
        elif "AIPLSAL" in str(row['Transaction Remarks']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Suspense A/c."
            df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
            df1.at[index, "H1 Ledger"] = 'Xyz'
            df1.at[index, "H1 Confidence"] = 0.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "AIPLSUREFLOORDA" in str(row['Transaction Remarks']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Suspense A/c."
            df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
            df1.at[index, "H1 Ledger"] = 'Xyz'
            df1.at[index, "H1 Confidence"] = 0.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
            
        elif "AIPLMIX" in str(row['Transaction Remarks']).strip():
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Suspense A/c."
            df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
            df1.at[index, "H1 Ledger"] = 'Xyz'
            df1.at[index, "H1 Confidence"] = 0.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
        
        
                
        if df1.at[index, 'Confidence Score (ML)'] < 0.20:
            df1.at[index, 'Tally Ledger Predicted (ML)'] = "Suspense A/c."
            df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
            df1.at[index, "H1 Ledger"] = 'Suspense A/c.'
            df1.at[index, "H1 Confidence"] = 0.0
            df1.at[index, "H2 Ledger"] = None
            df1.at[index, "H2 Confidence"] = None
            df1.at[index, "H3 Ledger"] = None
            df1.at[index, "H3 Confidence"] = None
                
    return df1


def TestAbhinavPostCleaningWithCsv(df1: pd.DataFrame, mapping_file_path: Union[str, Path], encoding: str = 'utf-8') -> pd.DataFrame:
    
    """
    Process a DataFrame by mapping 'Narration' values to ledger accounts using a CSV mapping file.

    The function drops rows with null 'Narration', then searches for keywords from the mapping
    file in the 'Narration' column (case-insensitive). It assigns the corresponding ledger
    value to 'Tally Ledger Predicted (ML)' and sets confidence scores and H1/H2/H3 ledger
    columns. If no keyword is found, it assigns 'Suspense' with zero confidence.

    Args:
        df1 (pd.DataFrame): Input DataFrame with a 'Narration' column.
        mapping_file_path (Union[str, Path]): Path to the CSV mapping file.
        encoding (str, optional): Encoding for the mapping file. Defaults to 'utf-8'.

    Returns:
        pd.DataFrame: Updated DataFrame with columns:
                      'Tally Ledger Predicted (ML)', 'Confidence Score (ML)',
                      'H1 Ledger', 'H1 Confidence', 'H2 Ledger', 'H2 Confidence',
                      'H3 Ledger', 'H3 Confidence'.

    Raises:
        ValueError: If 'Narration' column is missing or DataFrame is empty.
        FileNotFoundError: If the mapping file does not exist.
        Exception: For other unexpected errors during processing.
    """
    logger.info("Starting VISPostCleaningHDFC3648 processing.")
    
    # Validate input DataFrame
    if df1.empty:
        logger.error("Input DataFrame is empty.")
        raise ValueError("Input DataFrame is empty.")
    if 'Transaction Remarks' not in df1.columns:
        logger.error("Input DataFrame lacks 'Narration' column.")
        raise ValueError("Input DataFrame must have a 'Narration' column.")
    
    # Drop rows with null Narration
    original_len = len(df1)
    df1 = df1.dropna(subset=['Transaction Remarks']).copy()
    logger.info(f"Dropped {original_len - len(df1)} rows with null Narration. {len(df1)} rows remain.")
    
    # Initialize output columns if they don't exist
    output_columns = [
        'Tally Ledger Predicted (ML)', 'Confidence Score (ML)',
        'H1 Ledger', 'H1 Confidence',
        'H2 Ledger', 'H2 Confidence',
        'H3 Ledger', 'H3 Confidence'
    ]
    for col in output_columns:
        if col not in df1.columns:
            df1[col] = None
    
    # Load mapping DataFrame
    try:
        mapping_df = load_ledger_mappings(mapping_file_path, encoding)
    except Exception as e:
        logger.error(f"Failed to load mapping file {mapping_file_path}: {str(e)}")
        raise
    
    # Convert mapping keywords to uppercase for case-insensitive matching
    mapping_dict = mapping_df['Tally Ledger Predicted (ML)'].to_dict()
    # Create a dictionary with uppercase keywords
    mapping_dict_upper = {k.upper(): v for k, v in mapping_dict.items()}
    
    # Process each row
    for index, row in df1.iterrows():
        try:
            narration = str(row['Transaction Remarks']).strip()
            narration_upper = narration.upper()
            
            # Initialize default values
            ledger = 'Suspense'
            confidence = 0.0
            
            # Search for any keyword in Narration
            for keyword_upper, ledger_value in mapping_dict_upper.items():
                if keyword_upper in narration_upper:
                    ledger = ledger_value
                    confidence = 1.0
                    # Assign values
                    df1.at[index, 'Tally Ledger Predicted (ML)'] = ledger
                    df1.at[index, 'Confidence Score (ML)'] = confidence
                    df1.at[index, 'H1 Ledger'] = ledger
                    df1.at[index, 'H1 Confidence'] = confidence
                    df1.at[index, 'H2 Ledger'] = None
                    df1.at[index, 'H2 Confidence'] = None
                    df1.at[index, 'H3 Ledger'] = None
                    df1.at[index, 'H3 Confidence'] = None
                    break  # Use the first match
                
                if df1.at[index, 'Confidence Score (ML)'] < 0.20:
                    df1.at[index, 'Tally Ledger Predicted (ML)'] = "Suspense A/c."
                    df1.at[index, 'Confidence Score (ML)'] = 0.0  # No confidence
                    df1.at[index, "H1 Ledger"] = 'Suspense A/c.'
                    df1.at[index, "H1 Confidence"] = 0.0
                    df1.at[index, "H2 Ledger"] = None
                    df1.at[index, "H2 Confidence"] = None
                    df1.at[index, "H3 Ledger"] = None
                    df1.at[index, "H3 Confidence"] = None
        except Exception as e:
            logger.error(e)
            
    
    logger.info(f"Processed {len(df1)} rows. {df1['Tally Ledger Predicted (ML)'].value_counts().get('Suspense A/c', 0)} rows assigned 'Suspense'.")
    return df1


def load_ledger_mappings(file_path: Union[str, Path], encoding: str = 'utf-8') -> pd.DataFrame:
    """
    Load a CSV file into a pandas DataFrame, handling commas in values and setting
    'Transaction Remark Keyword' as the index.

    The CSV is expected to have two columns: 'Transaction Remark Keyword' and
    'Tally Ledger Predicted (ML)'. Rows are split on the first comma to preserve
    commas in the second column's values.

    Args:
        file_path (Union[str, Path]): Path to the CSV file.
        encoding (str, optional): File encoding. Defaults to 'utf-8'.

    Returns:
        pd.DataFrame: DataFrame with 'Transaction Remark Keyword' as index and
                      'Tally Ledger Predicted (ML)' as a column.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is empty, lacks required columns, or has invalid format.
        UnicodeDecodeError: If the encoding is incorrect.
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"File not found: {file_path}")
    if file_path.suffix.lower() != '.csv':
        logger.warning(f"File {file_path} is not a CSV file.")
    
    try:
        with file_path.open('r', encoding=encoding) as file:
            lines = file.readlines()
        
        if not lines:
            logger.error(f"File {file_path} is empty.")
            raise ValueError(f"File {file_path} is empty.")
        
        data = [line.strip().split(',', 1) for line in lines]
        
        if len(data[0]) != 2:
            logger.error(f"Invalid header in {file_path}: {data[0]}. Expected 2 columns.")
            raise ValueError("CSV header must have exactly two columns.")
        
        expected_columns = ['Transaction Remark Keyword', 'Tally Ledger Predicted (ML)']
        if data[0] != expected_columns:
            logger.error(f"Unexpected column names in {file_path}: {data[0]}. Expected {expected_columns}.")
            raise ValueError(f"CSV must have columns: {expected_columns}.")
        
        for i, row in enumerate(data[1:], start=1):
            if len(row) != 2:
                logger.warning(f"Invalid row {i} in {file_path}: {row}. Expected 2 columns.")
                raise ValueError(f"Row {i} has {len(row)} columns, expected 2.")
        
        df = pd.DataFrame(data[1:], columns=data[0])
        
        if df['Transaction Remark Keyword'].duplicated().any():
            duplicates = df[df['Transaction Remark Keyword'].duplicated(keep=False)]['Transaction Remark Keyword'].unique()
            logger.warning(f"Duplicate keywords found in {file_path}: {duplicates}")
        
        df.set_index('Transaction Remark Keyword', inplace=True)
        
        logger.info(f"Successfully loaded {file_path} with {len(df)} rows.")
        return df
    
    except UnicodeDecodeError as e:
        logger.error(f"Failed to decode {file_path} with encoding {encoding}: {str(e)}")
        raise UnicodeDecodeError(f"Invalid encoding for {file_path}.", *e.args[1:])
    except Exception as e:
        logger.error(f"Unexpected error loading {file_path}: {str(e)}")
        raise
