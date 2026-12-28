CREATE INDEX idx_orders_date ON orders(order_date, customer_id);
CREATE INDEX idx_complaints_date ON complaints(created_date, customer_id);
