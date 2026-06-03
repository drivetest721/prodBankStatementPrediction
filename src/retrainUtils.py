import os
import re
import json
import pickle
import traceback
import pandas as pd
import numpy as np
import joblib
import asyncio
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import pairwise
from sklearn.metrics import accuracy_score, precision_score
from database_utils import setUpDatabase, insertData
import time
import sqlalchemy.exc
from sqlalchemy import text, Tuple
from dbconfig import AsyncSessionLocal
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv

# Logging
from loggingUtils import setupLogging, logEvent
logger = setupLogging(r".\logs\retrain.log", "MainLogger")

# Config
from configUtils import CConfigReader
from configUtils import STR_CONFIG_COMPANY_PATH

# Async Embedding
from embeddingsUtils import COpenAIEmbedding

STR_H3_FILTER_LIST = "H3FilterList"
STR_LEDGER_ENCODER = "ledger_encoder"
STR_MASTER_LEDGER_NUMPY_FILE_PATH = "ledgerNumpyFilePath"
# Ensure database and tables exist


class CModelRetrainer:
    """
    Purpose:
      - Handles the entire re-training flow in an OOP structure:
         1) Data loading & concatenation
         2) Preprocessing (async embeddings + label encoding)
         3) Model training (with custom logic per bank)
         4) Saving model & encoder
         5) (Optional) Saving ledger embeddings & ledger encoder
    """

    def __init__(self,
                 strCompanyName: str,
                 strBankKey: str,
                 strDataDir: str,
                 strRetrainDataDir: str,
                 strModelsDir: str,
                 strEncoderDir: str,
                 strEmbeddingDir: str,
                 intDimensionSize: int,
                 intTreeSize: int,
                 intUserId: int,
                 bTest: bool = False,
                 bDebug: bool = False):
        """
        Inputs:
          strCompanyName : Name of the company (e.g. "airen_construction")
          strBankKey     : Bank key/identifier (e.g. "boi_1" or "icici_1")
          strDataDir     : Directory with .xlsx training data
          strModelsDir   : Directory to save newly trained model
          strEncoderDir  : Directory to save newly trained encoder
          bDebug         : Debug flag
        """
        self.strCompanyName = strCompanyName
        self.strBankKey     = strBankKey
        self.strDataDir     = strDataDir
        self.strRetrainDataDir = strRetrainDataDir
        self.strModelsDir   = strModelsDir
        self.strEncoderDir  = strEncoderDir
        self.strEmbeddingDir = strEmbeddingDir
        self.intDimensionSize = intDimensionSize
        self.intTreeSize = intTreeSize
        self.intUserId = intUserId
        self.bTest = bTest
        self.bDebug = bDebug
        
        self.bShouldUpdateConfig = None

        # Read config
        self.dictConfigCompany = CConfigReader.MSReadConfigCompany()
        # if needed: self.dictConfigBank = CConfigReader.MSReadConfigBankStatement()
        
        # Model info for this company & bank from config
        self.dictModelInfo = self.dictConfigCompany["models"][strCompanyName][strBankKey]
        
        # Parse key fields
        self.selectedColumns = self.dictModelInfo.get("selected_columns", [])
        self.strTarget       = self.dictModelInfo.get("target", "target")
        self.strEmbeddingCol = self.dictModelInfo.get("embedding_column", None)
        self.strEmbeddingTarget = self.dictModelInfo.get("embedding_target", None)
        self.intRetrainLowerThreshold = self.dictModelInfo.get("intRetrainLowerThreshold", None)
        
        # Create directories if not exist
        os.makedirs(self.strModelsDir, exist_ok=True)
        os.makedirs(self.strEncoderDir, exist_ok=True)

        # We will create the embedder for asynchronous embedding generation
        self.objEmbedder = COpenAIEmbedding(intDimesionSize = self.intDimensionSize)

        # Logging
        if self.bDebug:
            logEvent(logger, f"[CModelRetrainer] Initialized for {strCompanyName}-{strBankKey}", "info")

    # def load_and_concat_data(self) -> pd.DataFrame:
    #     """
    #     Purpose:
    #       - Loads .xlsx files from self.strDataDir, concatenates into a single DataFrame.
    #     Returns:
    #       A combined DataFrame or empty if fails/no data.
    #     """
    #     dfAll = pd.DataFrame()
    #     try:
    #         if not os.path.isdir(self.strDataDir):
    #             logEvent(logger, f"Data dir not found: {self.strDataDir}", "error")
    #             return dfAll

    #         file_list = [f for f in os.listdir(self.strDataDir) if f.endswith(".xlsx")]
    #         if not file_list:
    #             logEvent(logger, f"No .xlsx files found in {self.strDataDir}.", "warning")
    #             return dfAll

    #         for f in file_list:
    #             fPath = os.path.join(self.strDataDir, f)
    #             dfTemp = pd.read_excel(fPath)
    #             dfAll = pd.concat([dfAll, dfTemp], ignore_index=True)

    #         if dfAll.empty:
    #             logEvent(logger, "[load_and_concat_data] No data loaded/empty DataFrame.", "error")

    #         return dfAll

    #     except Exception as e:
    #         tb = traceback.format_exc()
    #         logEvent(logger, f"Error in load_and_concat_data: {tb}", "error")
    #         return pd.DataFrame()
    
    def load_and_concat_data(self) -> pd.DataFrame:
        """
        Purpose:
        - Loads .xlsx files from self.strDataDir and self.strRetrainDataDir, concatenates into a single DataFrame.
        Returns:
        A combined DataFrame or empty if fails/no data.
        """
        dfCombinedData = pd.DataFrame()

        def _loadFromDirectory(strDirectory: str, bIsRetrainDir: bool = False) -> pd.DataFrame:
            dfLocalData = pd.DataFrame()

            if not strDirectory or not os.path.isdir(strDirectory):
                if bIsRetrainDir:
                    logEvent(logger, f"[loadAndConcatData] Retrain data directory not found: {strDirectory}", "warning")
                else:
                    logEvent(logger, f"Primary data directory not found: {strDirectory}", "error")
                return dfLocalData

            lstFileNames = [strFile for strFile in os.listdir(strDirectory) if strFile.endswith(".xlsx")]
            if not lstFileNames:
                strLogLevel = "warning" if bIsRetrainDir else "error"
                logEvent(logger, f"No .xlsx files found in {strDirectory}.", strLogLevel)
                return dfLocalData

            for strFileName in lstFileNames:
                strFilePath = os.path.join(strDirectory, strFileName)
                dfTempData = pd.read_excel(strFilePath)
                dfLocalData = pd.concat([dfLocalData, dfTempData], ignore_index=True)

            return dfLocalData

        try:
            dfMainData = _loadFromDirectory(self.strDataDir, bIsRetrainDir=False)
            dfRetrainData = _loadFromDirectory(self.strRetrainDataDir, bIsRetrainDir=True)

            dfCombinedData = pd.concat([dfMainData, dfRetrainData], ignore_index=True)

            if dfCombinedData.empty:
                logEvent(logger, "[loadAndConcatData] No data loaded. DataFrame is empty.", "error")

            return dfCombinedData

        except Exception as e:
            strTraceback = traceback.format_exc()
            logEvent(logger, f"Error in loadAndConcatData: {strTraceback}", "error")
            return pd.DataFrame()


    async def preprocess_data(self, dfRaw: pd.DataFrame) -> tuple:
        """
        Purpose:
          1) Keep only selected columns
          2) Drop rows missing embedding column
          3) Generate embeddings (async)
          4) LabelEncode 'Tally Ledger'
          5) Return features(X), target(y), and the label encoder
        """
        try:
            dfAll = dfRaw.copy()

            # 1) Filter columns
            if self.selectedColumns:
                dfAll = dfAll[self.selectedColumns]
            else:
                logEvent(logger, "[preprocess_data] No 'selected_columns'; using all columns.", "warning")
            
            self.intTotalTxns = dfAll.shape[0]
            
            logEvent(logger, f"[preprocess_data] Dataframe size before preprocessing: {dfAll.shape[0]}", "info")

            # 2) Drop rows missing embedding col
            if not self.strEmbeddingCol or self.strEmbeddingCol not in dfAll.columns:
                logEvent(logger, f"Missing embedding col {self.strEmbeddingCol}.", "error")
                return pd.DataFrame(), pd.Series(), None
            dfAll.dropna(subset=[self.strEmbeddingCol], inplace=True)
            
            # filter_list = self.dictModelInfo[STR_H3_FILTER_LIST]
            
            try:
                filterListPath = rf".\config\{self.strCompanyName}_FilterList.txt"
                with open(filterListPath, "r", encoding="utf-8") as f:
                    filter_list = [line.strip() for line in f if line.strip()]
            except FileNotFoundError:
                logEvent(logger, f"[FilterList] File not found: {filterListPath}", "error")
                filter_list = []
    
            # Convert to string
            dfAll[self.strEmbeddingCol] = dfAll[self.strEmbeddingCol].astype(str)
            
            dfAll[self.strEmbeddingCol] = dfAll[self.strEmbeddingCol].str.upper()  # Convert to uppercase
            dfAll = dfAll[~dfAll[self.strEmbeddingCol].str.contains('|'.join(map(re.escape, filter_list)), na=False)]
            
            dfAll = dfAll[dfAll[self.strEmbeddingTarget].isin(
                dfAll[self.strEmbeddingTarget].value_counts()[lambda x: x >= self.intRetrainLowerThreshold].index
            )]  # Keep only those with at least 10 occurrences  
            
            # Drop rows where the label contains "as per details" (case-insensitive)
            dfAll = dfAll[~dfAll[self.strEmbeddingTarget].str.lower().str.contains("as per details", na=False)]

            
            dfAll = dfAll.reset_index()
            
            logEvent(logger, f"[preprocess_data] Dataframe size after preprocessing: {dfAll.shape[0]}", "info")

            # 3) Generate embeddings asynchronously
            seriesTexts = dfAll[self.strEmbeddingCol]
            logEvent(logger, "[preprocess_data] Embeddings started.", "info")
            dfEmbeddings = await self.objEmbedder.MGetEmbeddingsForSeries(seriesTexts)
            if dfEmbeddings.empty:
                logEvent(logger, "[preprocess_data] Embeddings empty. Cannot train.", "error")
                return pd.DataFrame(), pd.Series(), None
            else:
                logEvent(logger, "[preprocess_data] Embeddings Completed. Can train.", "info")

            # 4) Label Encode 'Tally Ledger'
            if self.strEmbeddingTarget not in dfAll.columns:
                logEvent(logger, "No column 'Tally Ledger Actual' to encode. Stopping.", "error")
                return pd.DataFrame(), pd.Series(), None

            labelEncoder = LabelEncoder()
            arrEncoded = labelEncoder.fit_transform(dfAll[self.strEmbeddingTarget])
            dfEncoded = pd.DataFrame(arrEncoded, columns=[self.strTarget])

            # Combine embeddings + target
            dfAllEmb = pd.concat([dfEmbeddings, dfEncoded], axis=1)

            # 5) Return X, y, labelEncoder
            dfXTrain = dfAllEmb.iloc[:, :-1]  # All but last col => embeddings
            pdYTrain = dfAllEmb.iloc[:, -1]   # Last col => target
            return dfXTrain, pdYTrain, labelEncoder

        except Exception as e:
            tb = traceback.format_exc()
            logEvent(logger, f"Error in preprocess_data: {tb}", "error")
            return pd.DataFrame(), pd.Series(), None

    def train_model(self,
                    dfX: pd.DataFrame,
                    pdY: pd.Series,
                    labelEncoder: LabelEncoder = None,
                    bDebug: bool = False) -> tuple:
        """
        Purpose:
         - Trains a RandomForest model with custom logic per bank

        Returns:
        (model, labelEncoder)
        """
        try:
            if bDebug:
                logEvent(logger, "[train_model] Starting training logic...", "info")
                
            modelRandomForest = RandomForestClassifier(
                n_estimators=self.intTreeSize,
                random_state=42,
                max_features='sqrt',
                verbose=1,
                n_jobs=14
            )

            # Start timer
            startTime = time.time()

            X_np = dfX.to_numpy(dtype=np.float32)
            y_np = pdY.to_numpy()
            
            # modelRandomForest.fit(dfX, pdY)
            modelRandomForest.fit(X_np, y_np)

            # ✅ End timer
            self.intTrainingTimeSec = round(time.time() - startTime, 2)  # round to 2 decimal places
            
            # Predict on training data
            predictions = modelRandomForest.predict(X_np)
            
            # Calculate metrics
            self.floatAccuracy = accuracy_score(y_np, predictions)
            self.floatPrecision = precision_score(y_np, predictions, average='weighted', zero_division=0)

            dictMetrics = {
                "accuracy": round(self.floatAccuracy, 4),
                "precision": round(self.floatPrecision, 4)
            }

            if bDebug:
                logEvent(logger, f"[train_model] Accuracy: {dictMetrics['accuracy']}, Precision: {dictMetrics['precision']}", "info")

            return modelRandomForest, labelEncoder

        except Exception as e:
            tb = traceback.format_exc()
            if bDebug:
                print(f"[train_model] error: {tb}")
            logEvent(logger, f"Error during model training: {tb}", "error")
            return None, None

    async def save_model_and_encoder(self, model, labelEncoder):
        """
        Purpose:
          - Saves model & encoder with versioning
          - Updates config with new paths
        """
        try:
            strTimestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            # Model
            versionModel = self._MGetNextVersion(self.strModelsDir, fileType="model")
            self.strLatestModelName = f"rf_model_{self.strCompanyName}_v{versionModel}_{strTimestamp}.pkl"
            strModelPath = os.path.join(self.strModelsDir, self.strLatestModelName)
            joblib.dump(model, strModelPath)
            logEvent(logger, f"Model saved => {strModelPath}", "info")
            self.intModelSizeKB = round(os.path.getsize(strModelPath) / 1024)  # rounded to nearest KB
            logEvent(logger, f"Model size: {self.intModelSizeKB} KB", "info")
            
            # Encoder
            versionEnc = self._MGetNextVersion(self.strEncoderDir, fileType="encoder")
            self.strLatestEncoderName = f"rf_encoder_{self.strCompanyName}_v{versionEnc}_{strTimestamp}.pkl"
            strEncoderPath = os.path.join(self.strEncoderDir, self.strLatestEncoderName)
            with open(strEncoderPath, 'wb') as f:
                pickle.dump(labelEncoder, f)
            logEvent(logger, f"Encoder saved => {strEncoderPath}", "info")
            
            # # Update config with these new paths
            # self._MUpdateConfig(pathModel, pathEnc)
            
            # ✅ Load the latest model and encoder before prediction check
            strPrevModelPath = self.get_latest_model()
            strPrevEncoderPath = self.get_latest_encoder()
            modelPrev = joblib.load(strPrevModelPath)
            encoderPrev = joblib.load(strPrevEncoderPath)
            
            # ✅ Generate predictions using the new model
            bPredictionMatched = await self._MComparePredictionsWithReference(
                model=model,
                labelEncoder=labelEncoder,
                strTestInputFilePath=rf".\Tests\retrainUtils\{self.strCompanyName}\{self.strCompanyName}_Unittest.xlsx",
                strReferenceFilePath=rf".\Tests\retrainUtils\{self.strCompanyName}\reference\predictions.xlsx"
            )
            
            if not bPredictionMatched:
                logEvent(logger, "[PredictionCompare] Prediction output did NOT match reference. Skipping config update.", "warning")
                return
            
            # ✅ Check performance thresholds only if predictions match
            shouldUpdate = await self._MShouldUpdateConfigBasedOnMetrics()
            if shouldUpdate:
                self.bShouldUpdateConfig = True
                self._MUpdateConfig(strModelPath, strEncoderPath)
                logEvent(logger, "[save_model_and_encoder] Config updated with new model and encoder paths.", "info")
            else:
                self.bShouldUpdateConfig = False
                logEvent(logger, "[save_model_and_encoder] Skipped config update. New model didn't outperform previous one.", "info")
            
            
            # if not self.bTest:
            #     if shouldUpdate:
            #         self._MUpdateConfig(pathModel, pathEnc)
            #         logEvent(logger, "[save_model_and_encoder] Config updated with new model and encoder paths.", "info")
            #     else:
            #         logEvent(logger, "[save_model_and_encoder] Skipped config update. New model didn't outperform previous one.", "info")
            # else:
            #     logEvent(logger, "[save_model_and_encoder] bTest=True, config update skipped by design.", "info")

        except Exception as e:
            tb = traceback.format_exc()
            logEvent(logger, f"Error saving model & encoder: {tb}", "error")

    async def saveLedgersEmbeddings(self, bDebug: bool = False):
        """
        Purpose:
         - Reads an Excel file with ledger names
         - Generates embeddings via COpenAIEmbedding
         - Encodes ledger names
         - Saves as .npy (embeddings + encoded labels)
         - Saves ledger encoder as .pkl
         - Finally updates config with 'encoder_embedded'
        """
        try:
            # We'll place the ledger Excel in the same directory as 'strEncoderDir'
            ledgerFile = os.path.join(self.strEncoderDir, f"{self.strCompanyName}_ledgers.xlsx")
            if not os.path.exists(ledgerFile):
                logEvent(logger, f"No ledger file found => {ledgerFile}", "error")
                return

            dfLedgers = pd.read_excel(ledgerFile, skiprows=2)
            dfLedgers.dropna(subset=["Name of Ledger"], inplace=True)
            dfLedgers["Name of Ledger"] = dfLedgers["Name of Ledger"].astype(str)

            # Generate embeddings in batch
            ledgerNames = dfLedgers["Name of Ledger"].tolist()
            dfEmb = await self.objEmbedder.MGetEmbeddingsForSeries(pd.Series(ledgerNames))

            if dfEmb.empty:
                logEvent(logger, "Ledger embeddings empty => no file saved", "error")
                return

            # Encode ledger names
            objLabelEncoder = LabelEncoder()
            arrEnc = objLabelEncoder.fit_transform(dfLedgers["Name of Ledger"])

            # Combine
            arrEmb = dfEmb.values  # shape: (N, 1536)
            arrCombined = np.hstack([arrEmb, arrEnc.reshape(-1,1)])

            # # Save .npy
            # ledgerNpy = os.path.join(self.strEmbeddingDir, f"{self.strCompanyName}_ledger_embeddings.npy")
            # np.save(ledgerNpy, combined)
            
            # Versioning for .npy
            strTimestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            intNpyVersion = self._MGetNextVersion(self.strEmbeddingDir, fileType="ledgerNpy")
            self.strNpyFileName = f"{self.strCompanyName}_ledger_embeddings_v{intNpyVersion}_{strTimestamp}.npy"
            strNpyFilePath = os.path.join(self.strEmbeddingDir, self.strNpyFileName)
            np.save(strNpyFilePath, arrCombined)
            logEvent(logger, f"Ledger Embeddings saved => {strNpyFilePath}", "info")


            # # Save ledger encoder
            # verLedger = self._MGetNextVersion(self.strEmbeddingDir, fileType="ledgerEncoder")
            # # strTimestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            # ledgerEncName = f"ledger_encoder_{self.strCompanyName}_v{verLedger}_{strTimestamp}.pkl"
            # pathEnc = os.path.join(self.strEmbeddingDir, ledgerEncName)
            # with open(pathEnc, 'wb') as f:
            #     pickle.dump(labelEnc, f)

            # logEvent(logger, f"Saved ledger embeddings => {strNpyFilePath}", "info")
            # logEvent(logger, f"Saved ledger encoder => {pathEnc}", "info")
            
            # Save ledger encoder
            intLedgerEncoderVersion = self._MGetNextVersion(self.strEmbeddingDir, fileType="ledgerEncoder")
            self.strLedgerEncoderFileName = f"ledger_encoder_{self.strCompanyName}_v{intLedgerEncoderVersion}_{strTimestamp}.pkl"
            strLedgerEncoderFilePath = os.path.join(self.strEmbeddingDir, self.strLedgerEncoderFileName)

            with open(strLedgerEncoderFilePath, 'wb') as objFile:
                pickle.dump(objLabelEncoder, objFile)

            logEvent(logger, f"Saved ledger embeddings => {strNpyFilePath}", "info")
            logEvent(logger, f"Saved ledger encoder => {strLedgerEncoderFilePath}", "info")


            # Update config => "encoder_embedded": strLedgerEncoderFilePath and "ledgerNumpyFilePath": strNpyFilePath
            dictCompany = CConfigReader.MSReadConfigCompany()
            dictCompany["models"][self.strCompanyName][self.strBankKey][STR_LEDGER_ENCODER] = strLedgerEncoderFilePath
            dictCompany["models"][self.strCompanyName][self.strBankKey][STR_MASTER_LEDGER_NUMPY_FILE_PATH] = strNpyFilePath

            # Save config
            configFile = STR_CONFIG_COMPANY_PATH
            with open(configFile, "w", encoding="utf-8") as ff:
                json.dump(dictCompany, ff, indent=4)
            self.dictModelInfo = dictCompany["models"][self.strCompanyName][self.strBankKey]


            logEvent(logger, f"Updated config with ledger encoder => {strLedgerEncoderFilePath}", "info")

        except Exception as e:
            tb = traceback.format_exc()
            logEvent(logger, f"Error in saveLedgersEmbeddings => {tb}", "error")


    def _MGetNextVersion(self, dirPath: str, fileType: str = "model") -> int:
        """
        Finds next version # in dirPath for model/encoder/ledgerEncoder.
        """
        try:
            if fileType == "model":
                pat = rf"rf_model_{self.strCompanyName}_v(\d+)_\d{{8}}_\d{{6}}\.[pP][kK][lL]"
            elif fileType == "encoder":
                pat = rf"rf_encoder_{self.strCompanyName}_v(\d+)_\d{{8}}_\d{{6}}\.[pP][kK][lL]"
            elif fileType == "ledgerEncoder":
                pat = rf"ledger_encoder_{self.strCompanyName}_v(\d+)_\d{{8}}_\d{{6}}\.[pP][kK][lL]"
            elif fileType == "ledgerNpy":
                pat = rf"{self.strCompanyName}_ledger_embeddings_v(\d+)_\d{{8}}_\d{{6}}\.npy"
            else:
                pat = rf"rf_model_{self.strCompanyName}_v(\d+)_\d{{8}}_\d{{6}}\.[pP][kK][lL]"

            allFiles = os.listdir(dirPath)
            versions = []
            for f in allFiles:
                m = re.match(pat, f)
                if m:
                    versions.append(int(m.group(1)))
            if versions:
                return max(versions) + 1
            else:
                return 1
        except:
            return 1

    def _MUpdateConfig(self, pathModel: str, pathEnc: str):
        """
        Updates config with new 'ml_model' and 'encoder' paths.
        """
        try:
            dictConfigCompany = CConfigReader.MSReadConfigCompany()
            dictBankModel = dictConfigCompany["models"][self.strCompanyName][self.strBankKey]
            dictBankModel["ml_model"] = pathModel
            dictBankModel["encoder"]  = pathEnc

            # Save config
            import json
            configFile = STR_CONFIG_COMPANY_PATH
            with open(configFile, "w", encoding="utf-8") as f:
                json.dump(dictConfigCompany, f, indent=4)

            logEvent(logger, f"Updated config => ml_model={pathModel}, encoder={pathEnc}", "info")
        except Exception as e:
            tb = traceback.format_exc()
            logEvent(logger, f"Error updating config: {tb}", "error")


    def get_latest_model(self) -> str:
        """
        Retrieves the latest trained model.

        Returns:
            str: Path to the latest model file or empty string if none found.
        """
        try:
            pattern = rf"rf_model_{self.strCompanyName}_v(\d+)_\d{{8}}_\d{{6}}\.pkl"
            model_files = [f for f in os.listdir(self.strModelsDir) if re.match(pattern, f)]

            if not model_files:
                logEvent(logger, "No models found.", "error")
                return ""

            # Extract version & timestamp
            model_files_with_details = [
                (f, int(re.search(pattern, f).group(1)), datetime.strptime(re.search(r"(\d{8}_\d{6})", f).group(1), "%Y%m%d_%H%M%S"))
                for f in model_files
            ]
            model_files_with_details.sort(key=lambda x: (x[1], x[2]), reverse=True)

            latest_model_file = model_files_with_details[0][0]
            latest_model_path = os.path.join(self.strModelsDir, latest_model_file)

            # # Update config
            # self.config["models"][self.strCompanyName][self.strBankKey]["ml_model"] = latest_model_path
            # CConfigReader.save_config(self.config)

            logEvent(logger, f"Latest model found: {latest_model_path}", "info")
            return latest_model_path
        except Exception:
            logEvent(logger, f"Error retrieving the latest model: {traceback.format_exc()}", "error")
            return ""

    def get_latest_encoder(self) -> str:
        """
        Retrieves the latest trained encoder.

        Returns:
            str: Path to the latest encoder file or empty string if none found.
        """
        try:
            pattern = rf"rf_encoder_{self.strCompanyName}_v(\d+)_\d{{8}}_\d{{6}}\.pkl"
            encoder_files = [f for f in os.listdir(self.strEncoderDir) if re.match(pattern, f)]

            if not encoder_files:
                logEvent(logger, "No encoders found.", "error")
                return ""

            encoder_files_with_details = [
                (f, int(re.search(pattern, f).group(1)), datetime.strptime(re.search(r"(\d{8}_\d{6})", f).group(1), "%Y%m%d_%H%M%S"))
                for f in encoder_files
            ]
            encoder_files_with_details.sort(key=lambda x: (x[1], x[2]), reverse=True)

            latest_encoder_file = encoder_files_with_details[0][0]
            latest_encoder_path = os.path.join(self.strEncoderDir, latest_encoder_file)

            # # Update config
            # self.config["models"][self.strCompanyName][self.strBankKey]["encoder"] = latest_encoder_path
            # CConfigReader.save_config(self.config)

            logEvent(logger, f"Latest encoder found: {latest_encoder_path}", "info")
            return latest_encoder_path
        except Exception:
            logEvent(logger, f"Error retrieving the latest encoder: {traceback.format_exc()}", "error")
            return ""

    def get_latest_ledger_encoder(self) -> str:
        """
        Retrieves the latest ledger encoder.

        Returns:
            str: Path to the latest ledger encoder file.
        """
        try:
            pattern = rf"ledger_encoder_{self.strCompanyName}_v(\d+)_\d{{8}}_\d{{6}}\.pkl"
            ledger_encoder_files = [f for f in os.listdir(self.strEmbeddingDir) if re.match(pattern, f)]

            if not ledger_encoder_files:
                logEvent(logger, "No ledger encoders found.", "error")
                return ""

            ledger_encoder_files_with_details = [
                (f, int(re.search(pattern, f).group(1)), datetime.strptime(re.search(r"(\d{8}_\d{6})", f).group(1), "%Y%m%d_%H%M%S"))
                for f in ledger_encoder_files
            ]
            ledger_encoder_files_with_details.sort(key=lambda x: (x[1], x[2]), reverse=True)

            latest_ledger_encoder_file = ledger_encoder_files_with_details[0][0]
            latest_ledger_encoder_path = os.path.join(self.strEmbeddingDir, latest_ledger_encoder_file)

            # Update config
            self.dictModelInfo[STR_LEDGER_ENCODER] = latest_ledger_encoder_path
            CConfigReader.save_config(self.dictConfigCompany)

            logEvent(logger, f"Latest ledger encoder found: {latest_ledger_encoder_path}", "info")
            return latest_ledger_encoder_path
        except Exception:
            logEvent(logger, f"Error retrieving the latest ledger encoder: {traceback.format_exc()}", "error")
            return ""
    
    def get_latest_ledger_embedding_npy(self) -> str:
        """
        Retrieves the latest versioned ledger embedding .npy file.

        Returns:
            str: Path to the latest .npy file or empty string if not found.
        """
        try:
            strPattern = rf"{self.strCompanyName}_ledger_embeddings_v(\d+)_\d{{8}}_\d{{6}}\.npy"
            lstNpyFiles = [strFile for strFile in os.listdir(self.strEmbeddingDir) if re.match(strPattern, strFile)]

            if not lstNpyFiles:
                logEvent(logger, "No ledger .npy embedding files found.", "error")
                return ""

            lstNpyWithDetails = [
                (
                    strFile,
                    int(re.search(strPattern, strFile).group(1)),
                    datetime.strptime(re.search(r"(\d{8}_\d{6})", strFile).group(1), "%Y%m%d_%H%M%S")
                )
                for strFile in lstNpyFiles
            ]

            lstNpyWithDetails.sort(key=lambda x: (x[1], x[2]), reverse=True)

            strLatestNpyFile = lstNpyWithDetails[0][0]
            strLatestNpyPath = os.path.join(self.strEmbeddingDir, strLatestNpyFile)

            # Update config
            self.dictModelInfo[STR_MASTER_LEDGER_NUMPY_FILE_PATH] = strLatestNpyPath
            CConfigReader.save_config(self.dictConfigCompany)

            logEvent(logger, f"Latest ledger embedding .npy found: {strLatestNpyPath}", "info")
            return strLatestNpyPath

        except Exception:
            logEvent(logger, f"Error retrieving the latest ledger .npy: {traceback.format_exc()}", "error")
            return ""
        
    async def dbInsertion(self):
        
        await setUpDatabase(logger)
        
        modelRetrainingData = {
            "intUID": self.intUserId,
            "strCompanyName": self.strCompanyName,
            "strBankName": self.strBankKey,
            "intTotalTxns": self.intTotalTxns,
            "strModelName": self.strLatestModelName,
            "intModelSizeKB": self.intModelSizeKB,
            "intTrainingTimesec": self.intTrainingTimeSec,
            "strEncoderName": self.strLatestEncoderName,
            "floatAccuracy": self.floatAccuracy,
            "floatPrecision": self.floatPrecision,
            "bTest": self.bTest,
            }
        async with AsyncSessionLocal() as session:
            try:
                await insertData(logger, session, "modelRetraining", modelRetrainingData)
                logEvent(logger, "[dbInsertion] Model retraining metadata inserted successfully.", "info")
            except Exception:
                logEvent(logger, f"[dbInsertion] Error inserting model retraining log: {traceback.format_exc()}", "error")


    async def _MComparePredictionsWithReference(self, model, labelEncoder, strTestInputFilePath: str, strReferenceFilePath: str) -> bool:
       
        try:
            STR_DESCRIPTION_COLUMN = "Narration"
            STR_PREDICTED_COLUMN = "Predicted"

            dfInput = pd.read_excel(strTestInputFilePath)
            dfInput[STR_DESCRIPTION_COLUMN] = dfInput[STR_DESCRIPTION_COLUMN].astype(str)

            objEmbedder = COpenAIEmbedding(intDimesionSize=self.intDimensionSize)
            dfEmbeddings = await objEmbedder.MGetEmbeddingsForSeries(dfInput[STR_DESCRIPTION_COLUMN])
            if dfEmbeddings.empty:
                logEvent(logger, "[PredictionCheck] Embeddings failed on test input.", "error")
                return False

            arrInputX = dfEmbeddings.values.astype(np.float32)
            arrPredicted = model.predict(arrInputX)
            arrDecoded = labelEncoder.inverse_transform(arrPredicted)

            dfInput[STR_PREDICTED_COLUMN] = arrDecoded
            dfPrediction = dfInput[[STR_DESCRIPTION_COLUMN, STR_PREDICTED_COLUMN]]
            dfPrediction.to_excel(rf".\Tests\retrainUtils\{self.strCompanyName}\Input\Predictions_{self.strLatestModelName}.xlsx", index=False)

            dfReference = pd.read_excel(strReferenceFilePath)
            dfPredictionSorted = dfPrediction.sort_values(by=[STR_DESCRIPTION_COLUMN, STR_PREDICTED_COLUMN]).reset_index(drop=True)
            dfReferenceSorted = dfReference.sort_values(by=[STR_DESCRIPTION_COLUMN, STR_PREDICTED_COLUMN]).reset_index(drop=True)

            bMatched = dfPredictionSorted.equals(dfReferenceSorted)
            if bMatched:
                self.bMatched = True
                logEvent(logger, "[PredictionCheck] Prediction output matches reference.", "info")
            else:
                self.bMatched = False
                logEvent(logger, "[PredictionCheck] Prediction output does NOT match reference.", "warning")

            return bMatched

        except Exception:
            logEvent(logger, f"[PredictionCheck] Exception: {traceback.format_exc()}", "error")
            return False

    
    async def MasterLedgerDB(self):
    
        async with AsyncSessionLocal() as session:
            try:
                logEvent(logger, f"Inserting data into 'masterLedgers'...", "info")

                # self.dictConfigCompany = CConfigReader.MSReadConfigCompany()
                # self.dictModelInfo = self.dictConfigCompany["models"][self.strCompanyName][self.strBankKey]
                
                # File paths
                strNumpyFilePath = self.get_latest_ledger_embedding_npy()
                strEncoderPath = self.get_latest_ledger_encoder()

                # Load encoder
                try:
                    label_encoder = joblib.load(strEncoderPath)
                except FileNotFoundError:
                    raise Exception(f"Encoder file not found: {strEncoderPath}")
                
                # Load embeddings
                try:
                    ledger_embeddings = np.load(strNumpyFilePath)
                except FileNotFoundError:
                    raise Exception(f"File not found: {strNumpyFilePath}")

                # Load encoder
                try:
                    label_encoder = joblib.load(strEncoderPath)
                except FileNotFoundError:
                    raise Exception(f"Encoder file not found: {strEncoderPath}")

                # Create DataFrame
                df = pd.DataFrame(ledger_embeddings)
                df.columns = list(df.columns[:-1]) + ['MasterLedger']
                df['MasterLedger'] = label_encoder.inverse_transform(df['MasterLedger'].astype(int))
                df['MasterLedger'] = df['MasterLedger'].apply(lambda x: str(x) if pd.notna(x) else "")

                # Insert or Update DB
                for _, row in df.iterrows():
                    strLedgerName = row['MasterLedger']
                    blobEmbedding = np.array(row.drop('MasterLedger').values, dtype=np.float32).tobytes()

                    # Check for existing ledger
                    existing = await session.execute(
                        text("""
                            SELECT * FROM masterLedgers
                            WHERE intUserId = :userId AND strLedgerName = :ledgerName
                            LIMIT 1
                        """),
                        {"userId": self.intUserId, "ledgerName": strLedgerName}
                    )
                    existing_row = existing.fetchone()

                    if existing_row:
                        # Update the existing record
                        await session.execute(
                            text("""
                                UPDATE masterLedgers
                                SET blobLedgerEmbedding = :embedding,
                                    dateUpdatedOn = CURRENT_TIMESTAMP
                                WHERE intUserId = :userId AND strLedgerName = :ledgerName
                            """),
                            {
                                "embedding": blobEmbedding,
                                "userId": self.intUserId,
                                "ledgerName": strLedgerName
                            }
                        )
                    else:
                        # Insert new record
                        await insertData(logger, session, "masterLedgers", {
                            "intUserId": self.intUserId,
                            "strLedgerName": strLedgerName,
                            "blobLedgerEmbedding": blobEmbedding,
                            "dateCreatedOn": datetime.now(),
                            "dateUpdatedOn": datetime.now(),
                        })

                logEvent(logger, "Inserting/updating data into 'masterLedgers' completed...", "info")

                # Commit the transaction
                await session.commit()

            except Exception as e:
                logEvent(logger, f"Error inserting/updating masterLedger: {traceback.format_exc()}", "error")




    async def _MShouldUpdateConfigBasedOnMetrics(self) -> bool:
        try:
            async with AsyncSessionLocal() as session:
                result = await session.execute(
                    text("""
                        SELECT floatAccuracy, floatPrecision
                        FROM modelretraining
                        WHERE strCompanyName = :company AND strBankName = :bank
                        ORDER BY dateCreatedOn DESC
                        LIMIT 1
                    """),
                    {"company": self.strCompanyName, "bank": self.strBankKey}
                )
                row = result.fetchone()
                if row:
                    floatPrevAccuracy  = row[0] or 0.0
                    floatPrevPrecision  = row[1] or 0.0
                    # Allow a 5% buffer
                    floatAccuracyLowerBound = floatPrevAccuracy * 0.95
                    floatPrecisionLowerBound = floatPrevPrecision * 0.95

                    return (self.floatAccuracy >= floatAccuracyLowerBound) and (self.floatPrecision >= floatPrecisionLowerBound)

                # No previous record exists, so allow config update
                return True

        except (sqlalchemy.exc.ProgrammingError, sqlalchemy.exc.OperationalError) as e:
            if "modelretraining" in str(e).lower():
                logEvent(logger, "[MShouldUpdateConfigBasedOnMetrics] Warning: Table 'modelretraining' does not exist.", "warning")
            else:
                logEvent(logger, f"[MShouldUpdateConfigBasedOnMetrics] Error: {traceback.format_exc()}", "error")
        except Exception as e:
            logEvent(logger, f"[MShouldUpdateConfigBasedOnMetrics] Error: {traceback.format_exc()}", "error")

        return True  # Fallback to safe behavior: allow config update


    def sendZohoMail(self, strSubject: str, strBody: str) -> bool:
        """
        Purpose:
        Sends an email using Zoho SMTP with subject and body to recipients loaded from .env

        Returns:
        bool : True if email sent successfully, else False
        """
        try:
            strSmtpServer = "smtp.zoho.in"
            intSmtpPort = 587

            strSenderEmail = os.getenv("ZOHO_SENDER_EMAIL")
            strPassword = os.getenv("ZOHO_APP_PASSWORD")
            lstRecipients = os.getenv("ZOHO_RECIPIENTS", "").split(",")

            objMessage = EmailMessage()
            objMessage["From"] = strSenderEmail
            objMessage["To"] = ", ".join(lstRecipients)
            objMessage["Subject"] = strSubject
            objMessage.set_content("This email contains an HTML formatted report.")
            objMessage.add_alternative(strBody, subtype='html')

            with smtplib.SMTP(strSmtpServer, intSmtpPort) as objServer:
                objServer.starttls()
                objServer.login(strSenderEmail, strPassword)
                objServer.send_message(objMessage)

            logEvent(logger, "[sendZohoMail] Email sent successfully.", "info")

            return True

        except Exception as objException:
            strError = f"[sendZohoMail] Failed to send email: {traceback.format_exc()}"
            logEvent(logger, strError, "error")
            return False
        
    async def getModelMetricsFromDB(self, strPrevModelName: str, strPrevEncoderName: str):
        """
        Fetches floatAccuracy and floatPrecision from the modelRetraining table
        for the given model and encoder names.

        Args:
            strPrevModelName (str): Previous model file name (e.g. rf_model_test_gwalia_v16_20250407_203743.pkl)
            strPrevEncoderName (str): Previous encoder file name (e.g. rf_encoder_test_gwalia_v16_20250407_203743.pkl)

        Returns:
            Optional[Tuple[float, float]]: (accuracy, precision) if found, else None
        """
        try:
            async with AsyncSessionLocal() as session:
                query = text("""
                    SELECT floatAccuracy, floatPrecision
                    FROM modelretraining
                    WHERE strModelName = :modelName AND strEncoderName = :encoderName
                    LIMIT 1
                """)
                result = await session.execute(query, {
                    "modelName": strPrevModelName,
                    "encoderName": strPrevEncoderName
                })

                row = result.fetchone()
                if row:
                    floatAccuracy, floatPrecision = row
                    logEvent(logger, f"[getModelMetricsFromDB] Accuracy: {floatAccuracy}, Precision: {floatPrecision}", "info")
                    return floatAccuracy, floatPrecision
                else:
                    logEvent(logger, f"[getModelMetricsFromDB] No record found for model: {strPrevModelName}, encoder: {strPrevEncoderName}", "warning")
                    return 0.00, 0.00

        except Exception as e:
            logEvent(logger, f"[getModelMetricsFromDB] Error: {traceback.format_exc()}", "error")
            return None