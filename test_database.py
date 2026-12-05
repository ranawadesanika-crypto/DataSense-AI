import streamlit as st
import pymysql

connection = pymysql.connect(
    host=st.secrets["mysql"]["host"],
    user=st.secrets["mysql"]["user"],
    password=st.secrets["mysql"]["password"],
    database=st.secrets["mysql"]["database"]
)

print("\nMYSQL CONNECTION SUCCESSFUL!")

with connection.cursor() as cursor:
    cursor.execute("SHOW TABLES")
    tables = cursor.fetchall()

    print("\nAVAILABLE TABLES:")

    for table in tables:
        print("-", table[0])

connection.close()

print("\nDATABASE TEST COMPLETED!")