# main.py
import os
import asyncio
import sys
import traceback
import argparse
import socket
import os
# Import necessary classes and functions
from predictionsUtils import main_test
from configUtils import CConfigReader
from dataUtils import CPreProcessBOI, CPreProcessICICI, CPreProcessBOB, CPreProcessHDFC
from loggingUtils import setupLogging, logEvent, getUID
from database_utils import batch_insert_logs
from dbconfig import get_db_session
import warnings
warnings.filterwarnings("ignore")

STR_MODELS_KEY_NAME = "models"
INT_UID = "UID"

logger = setupLogging(r".\logs\main.log", "MainLogger")

dictConfigBankStatement = CConfigReader.MSReadConfigBankStatement()

async def main(strCompanyName: str,
            strBankName: str,
            strFilePath: str, 
            bDevlopMode: bool = False,
            bDebug: bool = False,
            strClientREQID: str = ""):
    """
    1) Preprocess data (Load & Clean)
    2) Pass preprocessed data to main_test() for further processing
    """
    try:
        dictConfigCompany = CConfigReader.MSReadConfigCompany()
        # self.dictConfigBankStatements = CConfigReader.MSReadConfigBankStatement()
        dictBankModelInfo = dictConfigCompany[STR_MODELS_KEY_NAME][strCompanyName][strBankName]
        
        intUserId = dictBankModelInfo[INT_UID]

        getUID(intUserId)
        # 1) Preprocess Data (Embedding) - Moved from main_test()
        logEvent(logger, "Starting Data Preprocessing...", "info")

        

        if strBankName == "Bank of India":
            objPre = CPreProcessBOI(
                strCompanyName = strCompanyName,
                strBankName=strBankName,
                strFilePath=strFilePath,
                bDebug= bDebug
            )
        elif strBankName == "ICICI" :
            objPre = CPreProcessICICI(
                strCompanyName = strCompanyName,
                strBankName=strBankName,
                strFilePath=strFilePath,
                strSkipRows = 16,
                strSkipFooter=38,
                # strSkipFooter=37,
                strSheetName= "Sheet0",
                bDebug= bDebug
            )
        
        elif strBankName == "BOB":
            objPre = CPreProcessBOB(
                strCompanyName = strCompanyName,
                strBankName=strBankName,
                strFilePath=strFilePath,
                strSkipRows = 9,
                strSkipFooter = 2,
                # strSheetName= "Table 1",
                bDebug= bDebug
            )
            
        elif strBankName == "HDFC_2732":
            objPre = CPreProcessHDFC(
                strCompanyName = strCompanyName,
                strBankName=strBankName,
                strFilePath=strFilePath,
                strSkipRows = 20,
                strSkipFooter = 26,
                # strSheetName= "Sheet1",
                bDebug= bDebug
            )
            
        elif strBankName == "HDFC_3648":
            objPre = CPreProcessHDFC(
                strCompanyName = strCompanyName,
                strBankName=strBankName,
                strFilePath=strFilePath,
                strSkipRows = 20,
                strSkipFooter = 18,
                # strSheetName= "Sheet1",
                bDebug= bDebug
            )

        dfBankStatement = await objPre.MPreProcess()

        logEvent(logger, "Data Preprocessing Complete. Passing to main_test...", "info")

        strFileName = os.path.splitext(os.path.basename(strFilePath))[0]
        
        # 2) Call main_test() with the processed data
        await main_test(dfBankStatement =dfBankStatement,
                        strCompanyName = strCompanyName,
                        strBankName = strBankName,
                        strFileName= strFileName,
                        strFilePath= strFilePath,
                        bDevlopMode= bDevlopMode,
                        bDebug= bDebug,
                        strClientREQID=strClientREQID
                        )
        async for session in get_db_session():
                await batch_insert_logs(session)

    except KeyboardInterrupt:
        logEvent(logger, "Execution interrupted by user.", "error")
    except Exception as e:
        logEvent(logger, f"An error occurred in main():", "error")
        logEvent(logger, traceback.format_exc(), "error")


if __name__ == "__main__":
    
    username = os.getlogin()
    # Get the computer name
    computer_name = socket.gethostname()
    
    # if computer_name == "mitul": # D006 | rutvik | mitul
    
    #     strCompanyName = "gwalia"                   # airen_construction | test_parag_traders | test_gwalia | gwalia | test_vis | test_abhinavInfra
        
    #     if strCompanyName == "airen_construction":
    #         strBankName= "Bank of India"
    #         strFilePath=r"\\192.168.1.15\user_data\RUTVIK\Documents\Daily files\Airen by Vinay Ji\1 AIREN CONSTRUCTION PVT. LTD. 25 dec to 2 jan.xls"
    #     elif strCompanyName == "test_parag_traders":
    #         strBankName= "ICICI Bank"
    #         strFilePath=r"\\192.168.1.15\user_data\RUTVIK\Documents\Daily files\PArag by Shubham Ji\Input\1 Parag 2 Jan 2025.xlsx"
    #     elif strCompanyName == "test_gwalia" or strCompanyName == "gwalia":
    #         strBankName= "BOB"
    #         strFilePath= r"H:\DEVELOPER_PUBLIC\interns\Nisarg\BankSatatementsTestFiles\Gwalia_Test.csv"
    #     elif strCompanyName == "test_gwalia" or strCompanyName == "gwalia":
    #         strBankName= "BOB"
    #         strFilePath= r"H:\AI Data\DailyData\Gwalia\2025_03_30\OpTransactionHistoryUX530-03-2025.csv"
    #     elif strCompanyName == "test_abhinavInfra":
    #         strBankName= "ICICI"
    #         strFilePath=r"H:\DEVELOPER_PUBLIC\interns\Nisarg\BankSatatementsTestFiles\AbhinavTest - Copy3.xlsx"
    #     elif strCompanyName == "test_vis" or strCompanyName == "vis":
    #         strBankName= "HDFC_3648"    # HDFC_2732 | HDFC_3648 
            
    #         if strBankName == "HDFC_2732":
    #             strFilePath= r"Y:\AI Data\30_BankStatementsByVedansh\1. Bank statements\2732 (1.4.24 TO 27.2.25) - Copy.xls"
    #         if strBankName == "HDFC_3648":
    #             strFilePath= r"H:\DEVELOPER_PUBLIC\interns\Nisarg\BankSatatementsTestFiles\Vedansh_3648.xls"
        
    #     try:
    #         print("Company Name:", strCompanyName,"| Bank Name:", strBankName)
    #         asyncio.run(main(strCompanyName, strBankName, strFilePath, bDevlopMode = False, bDebug=True,strClientREQID))
    #     except Exception as e:
    #         logEvent(logger, f"Critical Error: {str(e)}", "error")
            
    
    if username == 'accuvelocityai':    # Production PC (accuvelocityai)
        # Set up argument parser
        parser = argparse.ArgumentParser(description="Run the bank statement prediction process.")
        parser.add_argument("--strClientREQID", required=True, help="strClientREQID")
        parser.add_argument("--company", required=True, help="Name of the company.")
        parser.add_argument("--bank", required=True, help="Name of the bank.")
        parser.add_argument("--file", required=True, help="Path to the new data file.")
        parser.add_argument("--debug", action="store_true", help="Enable debug mode.")
        
        # Parse arguments
        args = parser.parse_args()

        # Run the app function with parsed arguments
        asyncio.run(main(
            strCompanyName=args.company,
            strBankName=args.bank,
            strFilePath=args.file,
            bDebug=args.debug,
            strClientREQID = args.strClientREQID
        ))
        # strCompanyName = "test_abhinavInfra"  
        # strBankName= "ICICI"
        # strFilePath=r"H:\AI Data\Abhinav Infrabuild PVT. LTD\Bank Statements\BANK STATEMENT_01_APR_25_TO_23_APR_25.xlsx"
        # try:
        #     print("Company Name:", strCompanyName,"| Bank Name:", strBankName)
        #     asyncio.run(main(strCompanyName, strBankName, strFilePath, bDevlopMode = False, bDebug=True))
        # except Exception as e:
        #     logEvent(logger, f"Critical Error: {str(e)}", "error")