import os
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy import text
from dbconfig import async_engine, AsyncSessionLocal, Base, TABLE_MODELS
from loggingUtils import logEvent
import asyncio
from configUtils import CConfigReader
from datetime import datetime
from loggingUtils import LOG_STORAGE  # Import collected logs
import logging

DB_NAME = os.getenv("DB_NAME")

async def setUpDatabase(objLogger):
    """
    Ensures the database exists and **creates missing tables dynamically** from `TABLE_MODELS`.
    """
    logEvent(objLogger, "Checking database existence...", "info")

    # Create a temporary engine to check database existence
    driver = os.getenv("DB_DRIVER").replace("+pymysql", "+aiomysql")
    async_temp_engine = create_async_engine(
        f"{driver}://{os.getenv('DB_USERNAME')}:{os.getenv('DB_PASSWORD')}@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/mysql"
    )

    async with async_temp_engine.connect() as connection:
        result = await connection.execute(
            text(f"SELECT SCHEMA_NAME FROM INFORMATION_SCHEMA.SCHEMATA WHERE SCHEMA_NAME = '{DB_NAME}'")
        )
        database_exists = result.fetchone() is not None

    if not database_exists:
        logEvent(objLogger, f"Database '{DB_NAME}' does not exist. Creating...", "info")
        async with async_temp_engine.connect() as connection:
            await connection.execute(text(f"CREATE DATABASE {DB_NAME}"))
        logEvent(objLogger, f"Database '{DB_NAME}' created successfully.", "info")

    # ✅ **Ensure all tables in TABLE_MODELS exist**
    async with async_engine.begin() as conn:
        for table_name, table_class in TABLE_MODELS.items():
            result = await conn.execute(
                text(f"SELECT 1 FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_SCHEMA = '{DB_NAME}' AND TABLE_NAME = '{table_name}'")
            )
            table_exists = result.fetchone() is not None

            if not table_exists:
                logEvent(objLogger, f"Creating table '{table_name}'...", "info")
                await conn.run_sync(Base.metadata.create_all)
                logEvent(objLogger, f"Table '{table_name}' created successfully!", "info")
                # ✅ Alter columns ONLY if table is 'statements'
                if table_name == "statements":
                    for column_name in ["blobFileObj", "blobResponseExcel", "blobResponseXml"]:
                        result = await conn.execute(
                            text(f"""
                                SELECT DATA_TYPE 
                                FROM INFORMATION_SCHEMA.COLUMNS 
                                WHERE TABLE_SCHEMA = '{DB_NAME}' 
                                AND TABLE_NAME = '{table_name}' 
                                AND COLUMN_NAME = '{column_name}'
                            """)
                        )
                        row = result.fetchone()
                        if row and row[0].lower() != "longblob":
                            logEvent(objLogger, f"Altering column '{column_name}' in table '{table_name}' to LONGBLOB...", "info")
                            await conn.execute(text(f"""
                                ALTER TABLE `{DB_NAME}`.`{table_name}` 
                                MODIFY COLUMN `{column_name}` LONGBLOB
                            """))
                            logEvent(objLogger, f"Column '{column_name}' altered to LONGBLOB.", "info")

            else:
                logEvent(objLogger, f"Table '{table_name}' already exists. Skipping creation.", "info")
            

async def insertData(objLogger, session, table_name: str, data: dict):
    """
    Inserts data into the specified table after checking for duplicates.
    """
    try:
        table_class = TABLE_MODELS.get(table_name)
        if not table_class:
            logEvent(objLogger, f"Table '{table_name}' does not exist!", "error")
            return None  

        # # 🚀 **DUPLICATE CHECK: Transactions Table (Across All Statements)**
        # if table_name == "transactions":
        #     existing_txn = await session.execute(
        #         text("""
        #             SELECT intTxnId FROM transactions 
        #             WHERE dateTxnDate = :dateTxnDate 
        #             AND strTxnDescription = :strTxnDescription
        #             AND fltBalance = :fltBalance
        #         """),
        #         {
        #             "dateTxnDate": data["dateTxnDate"],
        #             "strTxnDescription": data["strTxnDescription"],
        #             "fltBalance": data["fltBalance"]
        #         }
        #     )
        #     if existing_txn.fetchone():
        #         logEvent(
        #             objLogger, 
        #             f"Duplicate transaction found (across statements) for {data['dateTxnDate']} - {data['strTxnDescription']} - Balance: {data['fltBalance']}. Skipping insertion.", 
        #             "warning"
        #         )
        #         return None  # 🚨 SKIP INSERTION

        # # 🚀 **DUPLICATE CHECK: Statements Table**
        # if table_name == "statements":
        #     existing_stmt = await session.execute(
        #         text("SELECT intStatementId FROM statements WHERE strFileName = :strFileName"),
        #         {"strFileName": data["strFileName"]}
        #     )
        #     if existing_stmt.fetchone():
        #         logEvent(objLogger, f"Duplicate statement '{data['strFileName']}' found. Skipping insertion.", "warning")
        #         return None

        # # 🚀 **DUPLICATE CHECK: Predictions Table**
        # if table_name == "predictions":
        #     existing_pred = await session.execute(
        #         text("""
        #             SELECT intPredictionId FROM predictions 
        #             WHERE intTxnID = :intTxnID 
        #             AND strPredTallyLedgerH1 = :strPredTallyLedgerH1
        #             AND fltConfidenceScoreH1 = :fltConfidenceScoreH1
        #         """),
        #         {
        #             "intTxnID": data["intTxnID"],
        #             "strPredTallyLedgerH1": data["strPredTallyLedgerH1"],
        #             "fltConfidenceScoreH1": data["fltConfidenceScoreH1"]
        #         }
        #     )
        #     if existing_pred.fetchone():
        #         logEvent(objLogger, f"Duplicate prediction found for TxnID {data['intTxnID']}. Skipping insertion.", "warning")
        #         return None

        # # 🚀 **DUPLICATE CHECK: MasterLedgers Table**
        # if table_name == "masterLedgers":
        #     existing_ledger = await session.execute(
        #         text("SELECT intMasterLedgerId FROM masterLedgers WHERE strLedgerName = :strLedgerName"),
        #         {"strLedgerName": data["strLedgerName"]}
        #     )
        #     if existing_ledger.fetchone():
        #         logEvent(objLogger, f"Duplicate ledger '{data['strLedgerName']}' found. Skipping insertion.", "warning")
        #         return None

        # 🚀 **INSERT NEW RECORD**
        record = table_class(**data)
        session.add(record)
        await session.commit()
        await session.refresh(record)  # Get auto-incremented ID

        # 🚀 **RETURN INSERTED ID**
        if table_name == "statements":
            return record.intStatementId
        if table_name == "transactions":
            return record.intTxnId
        if table_name == "predictions":
            return record.intPredictionId
        if table_name == "masterLedgers":
            return record.intMasterLedgerId

    except Exception as e:
        logEvent(objLogger, f"Error inserting data into '{table_name}': {e}", "error")
        await session.rollback()
        return None  

    finally:
        await session.close()  



async def batch_insert_logs(session: AsyncSession):
    """
    Bulk inserts logs into the database with proper connection handling.
    """

    try:
        log_entries = LOG_STORAGE
        # ✅ RECONNECT IF CONNECTION IS LOST
        async with session.begin():
            await session.execute(
                text("""
                    INSERT INTO logsBankStatement
                    (intUserId, strLogLevel, strCallerFunction, strLogMessage, dateCreatedOn)
                    VALUES (:intUserId, :strLogLevel, :strCallerFunction, :strLogMessage, NOW())
                """),
                log_entries
            )

        await session.commit()

    except Exception as e:

        # ✅ HANDLE CONNECTION RECONNECT
        if "NoneType' object has no attribute 'send'" in str(e):
            await asyncio.sleep(2)  # ✅ Small delay before reconnecting
            async with AsyncSessionLocal() as new_session:
                await batch_insert_logs(new_session, log_entries)

async def  fetchMetricsForStatement(objLogger,
                                    intStatementId: int,
                                    strFileName: str, 
                                    strCustomerName: str, 
                                    strBankAccountName: str,
                                    dtStartDate,
                                    dtEndDate,
                                    intXMLstatus,
                                    intTotalTxns,
                                    intDuplicateTxns,
                                    session,
                                    strCompanyName,
                                    duplicate_txn_ids) -> dict:
    """
    Fetches various metrics after all data has been inserted into the DB.

    Returns a dictionary with:
        - todayValue
        - fileName
        - receivedDate
        - totalTxns
        - nonSuspense
        - suspense
        - status
        - accuvelocityComments
    """

    # if strCustomerName == "Gwalia Sweets Pvt Ltd - (24-25)":
    #     suspense = "Xyz"
    # else:
    #     suspense = "Suspense"
    
    dictConfigCompany = CConfigReader.MSReadConfigCompany()
    
    # TODO Pass Customer Name here
    
    suspense = dictConfigCompany['models'][strCompanyName]['Suspense Ledger']
    
    sql_find_statement = text("""
        SELECT intStatementId
        FROM statements
        WHERE strFileName = :fileName
        ORDER BY intStatementId DESC
        LIMIT 1
    """)

    sql_count_all = text("""
        SELECT COUNT(*) as totalCount
        FROM transactions
        WHERE intStatementId = :statementId
    """)

    sql_count_non_suspense = text("""
        SELECT COUNT(*) as nonSuspenseCount
        FROM transactions
        WHERE intStatementId = :statementId
        AND strPredictedTallyLedger != :suspense
        AND bDuplicate = 0
    """).bindparams(suspense=suspense)

    sql_count_suspense = text("""
        SELECT COUNT(*) as suspenseCount
        FROM transactions
        WHERE intStatementId = :statementId
        AND strPredictedTallyLedger = :suspense
        AND bDuplicate = 0
    """).bindparams(suspense=suspense)

    sql_select_transactions = text("""
        SELECT
            intTxnId,
            dateTxnDate,
            strTxnDescription,
            fltTxnAmount,
            strPredictedTallyLedger,
            fltConfidenceScore
        FROM transactions
        WHERE intStatementId = :statementId
        ORDER BY dateTxnDate, fltTxnAmount DESC
    """)
    
    metrics = {
        "intStatementId": intStatementId,
        "CustomerName": strCustomerName,
        "Customer Bank Account Name": strBankAccountName,
        "Current Processing Stats": 0.0,
        "Bank Statement File Name": strFileName,
        "Start Execution Time": dtStartDate,
        "End Execution Time": dtEndDate,
        "Total No. of Transactions Found": 0,
        "Total No. of Predicted Transactions": 0,
        "Total No. of Suspense Transactions": 0,
        "Total No. of Duplicated Transactions": 0,
        "XML Status": 0,                
        "AccuVelocity Comments": "-",
        "Transactions":[]         
    }
    
    async with session:
        try:
            # 1) Find the statement ID for this fileName
            result_stmt = await session.execute(
                sql_find_statement.bindparams(fileName=strFileName)
            )
            row_stmt = result_stmt.fetchone()
            if not row_stmt:
                return metrics

            intStatementId = row_stmt[0]  


            # 2) Count total Txns
            result_all = await session.execute(
                sql_count_all.bindparams(statementId=intStatementId)
            )
            row_all = result_all.fetchone()
            total_txns = row_all[0] if row_all else 0

            # 3) Count non-suspense
            result_ns = await session.execute(
                sql_count_non_suspense.bindparams(statementId=intStatementId)
            )
            row_ns = result_ns.fetchone()
            non_suspense_count = row_ns[0] if row_ns else 0

            # 4) Count suspense
            result_sp = await session.execute(
                sql_count_suspense.bindparams(statementId=intStatementId)
            )
            row_sp = result_sp.fetchone()
            suspense_count = row_sp[0] if row_sp else 0
            
            detail_res = await session.execute(
                sql_select_transactions.bindparams(statementId=intStatementId)
            )
            rows = detail_res.fetchall()
            # build list of dicts
            transactions = [
                {
                    "SR No.":i+1,
                    "Transaction Date":            row[1],
                    "Description":      row[2],
                    "Amount":           row[3],
                    "PredictedTallyLedger":row[4],
                    "AV_XML_Status": (
                "Duplicate" if row[0] in duplicate_txn_ids else 
                "Suspense" if row[4] == suspense else "Success"
            )
                }
                for i, row in enumerate(rows)
            ]

            if intXMLstatus == 1:
                intXMLstatus = "Success"
            else:
                intXMLstatus = "Skipped"

            # Fill metrics
            metrics["Total No. of Transactions Found"] = intTotalTxns
            metrics["Total No. of Predicted Transactions"] = non_suspense_count
            metrics["Total No. of Suspense Transactions"] = suspense_count
            metrics["Total No. of Duplicated Transactions"] = intDuplicateTxns
            metrics['Transactions'] = transactions

            total_time_seconds = (suspense_count + non_suspense_count) * 30
            minutes = int(total_time_seconds // 60)
            seconds = int(total_time_seconds % 60)
            
            metrics["Current Processing Stats"] = f"{minutes:02d} Minutes :{seconds:02d} Seconds "
            
        
            if (intTotalTxns - intDuplicateTxns) == 0:
                metrics["AccuVelocity Comments"] = "All the given transactions in the uploaded files were Duplicated to ealier process !"
                intXMLstatus = "Skipped"
            else:
                metrics["AccuVelocity Comments"] = "-"
                
            # Add Conditional for Vedansh HDFC 3648
            
            if strBankAccountName == "HDFC - 50200015523648 Demo" and intTotalTxns != non_suspense_count:
                metrics["AccuVelocity Comments"] = f"Skipped {intTotalTxns - non_suspense_count} transactions, such as fee receipts or other non-suspense transactions."

            metrics["XML Status"] = intXMLstatus

            # Optional logging
            objLogger.info(f"Metrics for statementId={intStatementId}: {metrics}")

        except Exception as e:
            objLogger.error("Error while fetching metrics!")
            objLogger.error(e)

    return metrics


async def main():
    dictResult = await fetchMetricsForStatement(objLogger=logging.getLogger("Temp"),intStatementId=58, strFileName="BANK STATEMENT_01_APR_25_TO_23_APR_25", strCustomerName="test_abhinavInfra", strBankAccountName="ICICI",dtEndDate="2025-04-30 13:42:22", dtStartDate="2025-04-30 13:42:22")
    print(dictResult)
if __name__ == "__main__":
    asyncio.run(main())