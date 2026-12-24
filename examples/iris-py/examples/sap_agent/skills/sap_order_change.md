# SAP order change procedure

Use this procedure whenever a user asks to change the quantity of an order.

1. **Load the context.** Read the order with `sap.get_order` and confirm its item,
   current quantity, status and revision.
2. **Change with the safe tool.** Call `sap.change_order` with `order_id` and the
   new positive integer `quantity`. This tool is unsafe and requires human approval
   with scope `sap:approve`; the turn parks until a manager decides.
3. **Handle pending (SAP busy).** If the tool returns `status: pending` the turn
   parks for a delay wakeup and iris retries the call automatically.
4. **Handle unconfirmed (timeout or crash).** If the result is
   `status: unconfirmed`, the change may or may not have been applied. Never retry
   blindly. Call `sap.order_status` (or `sap.get_order`) and compare quantity and
   revision with the expected values.
5. **Report.** State the verified order quantity, status and revision. Only retry a
   change if verification shows it was not applied.
