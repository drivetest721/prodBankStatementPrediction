import os
import asyncio
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from dbconfig import AsyncSessionLocal
from dbconfig import TABLE_MODELS  # Import ORM Models
from loggingUtils import setupLogging, logEvent

logger = setupLogging("logs/blob_retrieval.log", "BlobRetrievalLogger")

async def retrieve_and_save_blob(intStatementId: int, output_dir: str):
    """
    Retrieves Excel & XML BLOB files from the database and saves them to the filesystem.

    Inputs:
        intStatementId: The Statement ID to fetch the blob files (Primary Key).
        output_dir: The directory where the files should be saved.

    Outputs:
        Saves `xlsx` and `xml` files in `output_dir`.
    """
    async with AsyncSessionLocal() as session:
        try:
            # ✅ Fetch Statement Entry
            statement_table = TABLE_MODELS["statements"]
            stmt = select(statement_table).where(statement_table.intStatementId == intStatementId)
            result = await session.execute(stmt)
            statement = result.scalars().first()

            if not statement:
                logEvent(logger, f"Statement ID {intStatementId} not found.", "error")
                return

            # ✅ Ensure output directory exists
            os.makedirs(output_dir, exist_ok=True)

            # ✅ Save Excel File
            if statement.blobResponseExcel:
                excel_path = os.path.join(output_dir, f"{statement.strFileName}.xlsx")
                with open(excel_path, "wb") as file:
                    file.write(statement.blobResponseExcel)
                logEvent(logger, f"Excel file saved: {excel_path}", "info")

            # ✅ Save XML File
            if statement.blobResponseXml:
                xml_path = os.path.join(output_dir, f"{statement.strFileName}.xml")
                with open(xml_path, "wb") as file:
                    file.write(statement.blobResponseXml)
                logEvent(logger, f"XML file saved: {xml_path}", "info")

        except Exception as e:
            logEvent(logger, f"Error retrieving BLOB for Statement ID {intStatementId}: {str(e)}", "error")

# ✅ Example Usage
if __name__ == "__main__":
    statement_id = 9  # Replace with actual statement ID
    output_directory = "retrieved_files"  # Where to save the files
    asyncio.run(retrieve_and_save_blob(statement_id, output_directory))
